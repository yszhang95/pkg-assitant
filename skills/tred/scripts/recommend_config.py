#!/usr/bin/env python3
"""TRED config recommender — composes a complete config.yaml for `tred fullsim`.

Inputs are the user's actual run materials (input HDF5, geometry YAMLs,
response NPZ, GPU capacity, noise levels). Output is a single YAML the
user can pass directly to `tred -c <yaml> fullsim ...` — no further
guessing needed.

What the recommender derives (instead of leaving to the LLM):

  * `convo_o_shape` — per-lane FFT size, sized for linear convolution
    via `dft_shape(signal//lacing, response//lacing)` =
    `(npixpersuper + response.shape//lacing - 1)` per axis, rounded up
    to the cuFFT-cost-optimal 5-smooth integer (no lacing-divisibility
    constraint — that was removed from upstream
    `tred.plots.graph_effq._validate_shapes`). A picked-from-thin-air
    value smaller than the per-lane target yields circular convolution
    and wrong physics; the user must NOT have to figure this out.
  * `chunksum_i_shape` — gcd-driven divisor of both `chunk_shape` and
    `convo_o_shape` per axis (largest valid divisor; smaller values
    only help if memory binds). Always satisfies the divisibility
    constraints `_validate_shapes` checks.
  * `batch_scheme` — `[raster_chunk, convo_chunk]`. Tuned to keep
    effq/chunksum_q (∝ batch_scheme[0]) and convo (∝ ⌈N_active /
    batch_scheme[1]⌉) under `--gpu-bytes * 0.85`. `chunksum_readout`
    has no config knob; if it overruns we surface that explicitly so
    the user escalates to a bigger GPU instead of breaking physics by
    cutting `twindow_max`.
  * `module_yaml`, `tile_yaml`, `response_path` — copied through.
  * `uncorr_noise`, `thres_noise`, `reset_noise` — converted from
    user-supplied electrons to **ke⁻** (the unit TRED's noise model
    consumes). Field names match `tred.plots.graph_effq.fullsim`'s
    `config.get(...)` keys exactly (`uncorr_noise`, NOT
    `uncorrelated_noise`; `thres_noise`, NOT `discriminator_noise`).
  * `threshold` — left in electrons per `graph_effq.py:706`.
  * `device` — `cuda` if a GPU is available (use `--device cpu` to
    override or set `--gpu-bytes 0`).

What the recommender does NOT touch (TRED's own defaults apply):

  * `lifetime`, `drtoa`, `tspace`, `pitch`, `pspace` — read from the
    response NPZ at runtime (`graph_effq.py:738-747`).
  * Anything you didn't pass via `--config` or a CLI flag.

CLI
---

    recommend_config.py --in <hdf5> \\
                        --module-yaml <module.yaml> \\
                        --tile-yaml <tile.yaml> \\
                        --response <response.npz> \\
                        --gpu-bytes <N> \\
                        [--uncorr-noise E --thres-noise E --reset-noise E] \\
                        [--threshold E] \\
                        [--lifetime US] \\
                        [--device cuda|cpu] \\
                        [--config <user_overrides.yaml>] \\
                        [--output config.yaml] \\
                        [--report report.json]

Noise CLI values are in **electrons** (the user's natural unit); the
recommender writes them as ke⁻ in the YAML by dividing by 1000.

Response file MUST be `.npz` with the same keys
`tred.plots.graph_effq.fullsim` reads (`npath`, `time_tick`,
`drift_length`, `bin_size`, `response`). `.npy` raw arrays are
rejected with a one-line conversion command in the error.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import estimate_memory as em      # noqa: E402  — sibling helper
import validate_shapes as vs       # noqa: E402  — sibling helper


# ---------------------------------------------------------- auto-discovery

# Bundled checkout of TRED ships its own geometry under
# workspaces/packages/tred/tests/nd_geometry/. We use this as a
# fallback when the user's input dir doesn't have one.
SKILL_REPO_ROOT = Path(__file__).resolve().parents[3]
BUNDLED_NDLAR_GEOMETRY = (
    SKILL_REPO_ROOT / "workspaces" / "packages" / "tred" / "tests" / "nd_geometry"
)


def _classify_geometry_yaml(path: Path) -> str | None:
    """Return 'module' if the YAML looks like a TRED module YAML
    (tpc_offsets + drift_length), 'tile' if a tile-layout YAML
    (pixel_pitch + tile_indeces), else None.
    """
    try:
        data = yaml.safe_load(path.read_text())
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    if "tpc_offsets" in data and "drift_length" in data:
        return "module"
    if "pixel_pitch" in data and "tile_indeces" in data:
        return "tile"
    return None


def _candidate_geometry_dirs(input_path: Path, override: Path | None) -> list[Path]:
    """Search order for geometry directory."""
    out: list[Path] = []
    if override is not None:
        out.append(override)
    # Walk up from input looking for `tests/nd_geometry/` or `nd_geometry/`.
    cur = input_path.resolve().parent
    while cur != cur.parent:
        for sub in ("tests/nd_geometry", "nd_geometry", "tests/playground"):
            cand = cur / sub
            if cand.is_dir():
                out.append(cand)
        cur = cur.parent
    # Skill's bundled geometry as last resort.
    if BUNDLED_NDLAR_GEOMETRY.is_dir():
        out.append(BUNDLED_NDLAR_GEOMETRY)
    # Dedupe while preserving order.
    seen: set[str] = set()
    deduped: list[Path] = []
    for p in out:
        s = str(p.resolve())
        if s not in seen:
            seen.add(s)
            deduped.append(p)
    return deduped


def discover_geometry(
    input_path: Path,
    override_dir: Path | None,
    explicit_module: Path | None,
    explicit_tile: Path | None,
) -> tuple[Path, Path, str]:
    """Find (module_yaml, tile_yaml, source_dir) by content sniffing.

    Explicit overrides win. Otherwise: walk up from input_path's parent
    looking for tests/nd_geometry / nd_geometry / tests/playground; in
    each, classify YAMLs by content. Stop at first dir with exactly one
    module + one tile candidate.
    """
    if explicit_module and explicit_tile:
        return explicit_module, explicit_tile, "user-specified"

    for d in _candidate_geometry_dirs(input_path, override_dir):
        modules: list[Path] = []
        tiles: list[Path] = []
        for y in sorted(d.glob("*.yaml")):
            kind = _classify_geometry_yaml(y)
            if kind == "module":
                modules.append(y)
            elif kind == "tile":
                tiles.append(y)
        chosen_module = explicit_module or (modules[0] if len(modules) == 1 else None)
        chosen_tile = explicit_tile or (tiles[0] if len(tiles) == 1 else None)
        if chosen_module and chosen_tile:
            return chosen_module, chosen_tile, str(d)
        if (modules and not chosen_module) or (tiles and not chosen_tile):
            # Found a geometry dir with ambiguity; report it instead of
            # silently moving on — the user almost certainly meant this dir.
            raise SystemExit(
                f"\nERROR: ambiguous geometry in {d}\n"
                f"  module candidates (need exactly 1): {[str(m) for m in modules]}\n"
                f"  tile candidates   (need exactly 1): {[str(t) for t in tiles]}\n"
                f"Pass --module-yaml and --tile-yaml explicitly.\n"
            )

    raise SystemExit(
        f"\nERROR: no geometry directory found relative to {input_path}.\n"
        f"Searched (in order): "
        + ", ".join(str(d) for d in _candidate_geometry_dirs(input_path, override_dir))
        + "\nPass --geometry-dir <path> or --module-yaml / --tile-yaml explicitly.\n"
    )


def discover_response(input_path: Path, explicit: Path | None) -> Path:
    """Find a response NPZ next to the input. Explicit override wins."""
    if explicit is not None:
        return explicit
    parent = input_path.resolve().parent
    npz = sorted(parent.glob("response*.npz"))
    if len(npz) == 1:
        return npz[0]
    if len(npz) > 1:
        raise SystemExit(
            f"\nERROR: {len(npz)} response*.npz files in {parent}; "
            f"pass --response <path> to disambiguate. Candidates:\n"
            + "\n".join(f"  {p}" for p in npz) + "\n"
        )
    npy = sorted(parent.glob("response*.npy"))
    if npy:
        n = npy[0]
        out = n.with_suffix(".npz")
        raise SystemExit(
            f"\nERROR: no response*.npz in {parent}, but found .npy "
            f"responses (TRED's `fullsim` requires .npz with metadata). "
            f"Found:\n"
            + "\n".join(f"  {p}" for p in npy) + "\n\n"
            f"Convert (npath=10 is the NDLAr default; verify against the\n"
            f"filename's binsize/pitch ratio):\n"
            f"  python -c \"import numpy as np; "
            f"a = np.load('{n}'); "
            f"np.savez('{out}', response=a, npath=10, "
            f"time_tick=0.05, drift_length=10.431, bin_size=0.04434)\"\n"
        )
    raise SystemExit(
        f"\nERROR: no response file (.npz or .npy) found in {parent}. "
        f"Pass --response <path> explicitly.\n"
    )


# ---------------------------------------------------------- GPU detection

def detect_gpu_bytes() -> tuple[int | None, str | None]:
    """Try to auto-detect the largest GPU's total memory in bytes.

    Order: pynvml (NVIDIA's own bindings, accurate) → nvidia-smi
    (universally available on Linux+NVIDIA) → torch (only if installed).

    Returns ``(bytes, source)`` where ``source`` is a short label for
    the YAML header, or ``(None, None)`` if no GPU can be detected.
    """
    # 1. pynvml — accurate and doesn't require torch.
    try:
        import pynvml   # type: ignore
        pynvml.nvmlInit()
        try:
            n = pynvml.nvmlDeviceGetCount()
            sizes: list[int] = []
            for i in range(n):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                info = pynvml.nvmlDeviceGetMemoryInfo(h)
                sizes.append(int(info.total))
            if sizes:
                return max(sizes), "pynvml"
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    # 2. nvidia-smi.
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        sizes_mib = [int(x.strip()) for x in result.stdout.splitlines() if x.strip()]
        if sizes_mib:
            return max(sizes_mib) * 1024 * 1024, "nvidia-smi"
    except Exception:
        pass
    # 3. torch (only if installed in the venv invoking the helper).
    try:
        import torch   # type: ignore
        if torch.cuda.is_available():
            sizes = [torch.cuda.get_device_properties(i).total_memory
                     for i in range(torch.cuda.device_count())]
            if sizes:
                return int(max(sizes)), "torch"
    except Exception:
        pass
    return None, None


# ----------------------------------------------------------- FFT smoothness

# Per the user's rule, cuFFT-friendly sizes are of the form
# ``2^N · 3^M · 5^L · 7^K`` with M, L, K ∈ {0, 1} (so the odd factor is
# one of {1, 3, 5, 7, 15, 21, 35, 105}; only N can grow). Among
# candidates ≥ target, we minimise an empirical cuFFT cost
#
#     cost(size) = size · (1 + 0.1·M + 0.15·L + 0.2·K)
#
# which penalises 3, 5, 7 factors progressively. This reproduces the
# user's preferences:
#   * target=120: 128 = 2^7 wins (cost=128) over 120 = 2³·3·5
#     (cost=150) and 140 = 2²·5·7 (cost=189).
#   * target=1431: 1536 = 2^9·3 (cost≈1690) wins over 2048 = 2^11
#     (cost=2048) and 1792 = 2^8·7 (cost≈2150).
# The `divisor` argument exists for future schemas that may need a
# divisibility constraint, but TRED no longer requires
# `convo_o_shape % lacing == 0`, so all current callers pass divisor=1.

CUFFT_COST_M = 0.10
CUFFT_COST_L = 0.15
CUFFT_COST_K = 0.20


def _smallest_pow2_at_least(n: int) -> int:
    if n <= 1:
        return 1
    p = 1
    while p < n:
        p *= 2
    return p


def cost_optimal_smooth(
    target: int, divisor: int = 1
) -> tuple[int, tuple[int, int, int, int], float]:
    """Smallest cuFFT-cost integer ≥ ``target`` of the form
    ``2^N · 3^M · 5^L · 7^K`` (M, L, K ∈ {0, 1}), with optional
    ``divisor`` constraint.

    Returns ``(size, (N, M, L, K), cost)``. If no valid candidate
    exists for a given (M, L, K) under the divisor constraint (e.g.
    pure 2^N is never divisible by 10), that branch is skipped.
    """
    best: tuple[int, tuple[int, int, int, int], float] | None = None
    target = max(1, int(target))
    for M in (0, 1):
        for L in (0, 1):
            for K in (0, 1):
                f = (3 ** M) * (5 ** L) * (7 ** K)
                weight = 1.0 + CUFFT_COST_M * M + CUFFT_COST_L * L + CUFFT_COST_K * K
                # Smallest 2^N · f ≥ target.
                base_N_size = _smallest_pow2_at_least(
                    max(1, (target + f - 1) // f)) * f
                size = base_N_size
                # Step up by factor of 2 until divisor-divisible (or we
                # exceed a sanity cap; pure 2^N can never become
                # divisible by 10, so skip after 30 doublings).
                attempts = 0
                while size % divisor != 0 and attempts < 30:
                    size *= 2
                    attempts += 1
                if size % divisor != 0:
                    continue
                # Recover N for the bookkeeping tuple.
                tmp = size // f
                N = 0
                while tmp > 1:
                    tmp //= 2
                    N += 1
                cost = size * weight
                if best is None or cost < best[2]:
                    best = (size, (N, M, L, K), cost)
    if best is None:
        # Fallback: just round up to a multiple of divisor.
        size = ((target + divisor - 1) // divisor) * divisor
        return size, (0, 0, 0, 0), float(size)
    return best


def next_smooth_divisible(n: int, divisor: int) -> int:
    """Compatibility shim. Returns the cost-optimal size."""
    return cost_optimal_smooth(n, divisor)[0]


# ----------------------------------------------------------- response

def load_response_npz(path: Path) -> dict[str, Any]:
    """Read the response NPZ; reject .npy with a clear error."""
    if not path.exists():
        raise FileNotFoundError(f"response file not found: {path}")
    if path.suffix.lower() != ".npz":
        raise SystemExit(
            f"\nERROR: response must be an .npz with keys "
            f"(npath, time_tick, drift_length, bin_size, response).\n"
            f"You passed {path} ({path.suffix}). TRED's `fullsim` itself "
            f"refuses .npy at graph_effq.py:738-749.\n\n"
            f"Quick conversion:\n"
            f"  python -c \"import numpy as np; "
            f"a = np.load('{path}'); "
            f"np.savez('{path.with_suffix('.npz')}', "
            f"response=a, npath=10, time_tick=0.05, drift_length=10.431, "
            f"bin_size=0.04434)\"\n\n"
            f"(Adjust npath/time_tick/drift_length/bin_size to match the\n"
            f"response array's actual generation parameters.)\n"
        )
    fres = np.load(path)
    required = {"npath", "time_tick", "drift_length", "bin_size", "response"}
    missing = required - set(fres.files)
    if missing:
        # Try to infer the missing keys from the filename. TRED
        # responses are typically named
        # ``response_v2a_distance_<X>cm_binsize_<Y>cm_tick<T>us(.npy/.npz)``,
        # which encodes drift_length / bin_size / time_tick. npath is
        # the rastering factor (impact points per pixel) and is almost
        # always 10 for NDLAr 4.434mm-pitch responses (= pitch / bin_size).
        import re
        defaults = {"npath": 10}
        m = re.search(r"distance_(\d+)p?(\d*)?cm", path.name)
        if m:
            whole, frac = m.group(1), m.group(2) or ""
            defaults["drift_length"] = float(f"{whole}.{frac}" if frac else whole)
        m = re.search(r"binsize_(\d+)p?(\d*)?cm", path.name)
        if m:
            whole, frac = m.group(1), m.group(2) or ""
            defaults["bin_size"] = float(f"{whole}.{frac}" if frac else whole)
        m = re.search(r"tick(\d+)p?(\d*)?us", path.name)
        if m:
            whole, frac = m.group(1), m.group(2) or ""
            defaults["time_tick"] = float(f"{whole}.{frac}" if frac else whole)
        # Show present keys + a one-shot fix.
        present = {k: float(fres[k]) if fres[k].ndim == 0 else f"<array {fres[k].shape}>"
                   for k in fres.files if k != "response"}
        fix_path = path.with_name(path.stem + "_complete.npz")
        savez_args = ["    "]
        for k in ("response", "npath", "time_tick", "drift_length", "bin_size"):
            if k == "response":
                savez_args.append(f"{k}=fres['response']")
            elif k in fres.files:
                savez_args.append(f"{k}=fres['{k}']")
            else:
                v = defaults.get(k, f"<MISSING — fill in>")
                savez_args.append(f"{k}={v!r}")
        snippet = (
            f"python -c \"import numpy as np; "
            f"fres = np.load('{path}'); "
            f"np.savez('{fix_path}', "
            + ", ".join(savez_args[1:])
            + ")\""
        )
        raise SystemExit(
            f"\nERROR: response NPZ {path} is missing keys: {sorted(missing)}.\n"
            f"  Present: {sorted(fres.files)}\n"
            f"  Required: {sorted(required)} (cf. graph_effq.py:738-747).\n\n"
            f"Inferred from filename: " + ", ".join(f"{k}={v}" for k, v in defaults.items()) + "\n\n"
            f"One-shot fix:\n  {snippet}\n\n"
            f"Then re-run with --response {fix_path}\n"
        )
    raw_shape = tuple(int(x) for x in fres["response"].shape)
    # tred.plots.graph_effq.fullsim feeds `fres["response"]` through
    # `ndlarsim(...)`, which does a quadrant_copy that doubles each
    # spatial axis (raw is one quadrant, output is the symmetric full
    # field). Time axis is unchanged. The convo / chunksum stages see
    # the post-ndlarsim shape, so we use it for shape derivation.
    effective_shape = (raw_shape[0] * 2, raw_shape[1] * 2, raw_shape[2])
    return {
        "npath": int(fres["npath"]),
        "time_tick": float(fres["time_tick"]),
        "drift_length": float(fres["drift_length"]),
        "bin_size": float(fres["bin_size"]),
        "response_shape_raw": raw_shape,
        "response_shape": effective_shape,
    }


# ----------------------------------------------------------- shape derivation

def derive_shapes(
    nimperpix: int,
    response_shape: tuple,
    npixpersuper: int = em.TRED_NPIXPERSUPER,
    ntickperslice: int = em.TRED_NTICKPERSLICE,
) -> dict[str, Any]:
    """Compute convo_o_shape, chunksum_i_shape, chunksum_readout_shape for
    a TRED ``LacedConvo`` setup, with FFT-friendly sizing.

    ``convo_o_shape`` is the **per-lane** FFT target: after
    de-interlacing, ``interlaced_symm_v2`` zero-pads each lane's signal
    ``(npixpersuper, npixpersuper, ntickperslice)`` to ``convo_o_shape``
    and runs the FFT there.  The minimum size for linear convolution is:

        per_lane_target[i] = chunk_shape[i] / lacing[i]
                           + response.shape[i] / lacing[i] - 1

    Round each axis up to the cuFFT-cost-optimal 5-smooth integer (no
    divisibility constraint — TRED removed
    `convo_o_shape[i] % lacing[i] == 0` from `_validate_shapes`):

        convo_o_shape[i] = cost_optimal_smooth(per_lane_target[i])

    For an NDLAr setup with response raw (25, 25, 2000) → effective
    (50, 50, 2000), npath=10, npixpersuper=4:
      * spatial: per_lane = 4 + 5 - 1 = 8     →  cost_optimal_smooth(8)    = 8
      * time   : per_lane = 32 + 2000 - 1 = 2031 → cost_optimal_smooth(2031) = 2048
    """
    chunk_shape = (npixpersuper * nimperpix, npixpersuper * nimperpix, ntickperslice)
    lacing = (nimperpix, nimperpix, 1)
    per_lane_target = tuple(
        chunk_shape[i] // lacing[i] + response_shape[i] // lacing[i] - 1
        for i in range(3)
    )
    convo_choices = tuple(
        cost_optimal_smooth(per_lane_target[i], 1) for i in range(3)
    )
    convo_o = tuple(c[0] for c in convo_choices)
    chunksum_i = pick_chunksum_i_shape(
        chunk_shape, convo_o, npixpersuper, ntickperslice)
    chunksum_readout = tuple(em.TRED_CHUNKSUM_READOUT_SHAPE)
    return {
        "chunk_shape": chunk_shape,
        "lacing": lacing,
        "per_lane_target": per_lane_target,
        "convo_o_shape": list(convo_o),
        "chunksum_i_shape": list(chunksum_i),
        "chunksum_readout_shape": list(chunksum_readout),
    }


def pick_chunksum_i_shape(
    chunk_shape: tuple,
    convo_o_shape: tuple,
    npixpersuper: int,
    ntickperslice: int,
) -> tuple:
    """Pick chunksum_i_shape that minimises memory while satisfying both
    divisibility constraints (must divide chunk_shape AND convo_o_shape
    per axis).

    ``chunksum_i_B ∝ N_active · prod(shape)``, so SMALLER is cheaper.
    TRED's natural unit (npixpersuper, npixpersuper, ntickperslice)
    matches the upstream module-level literal at graph_effq.py:74 and
    is always a divisor of chunk_shape. Use it when it also divides
    convo_o_shape (the common NDLAr case); otherwise fall back to
    ``gcd(chunk, convo)`` per axis, which is always valid but uses more
    memory.
    """
    natural = (int(npixpersuper), int(npixpersuper), int(ntickperslice))
    chunk_shape = tuple(int(x) for x in chunk_shape)
    convo_o_shape = tuple(int(x) for x in convo_o_shape)
    if (all(chunk_shape[i] % natural[i] == 0 for i in range(3)) and
            all(convo_o_shape[i] % natural[i] == 0 for i in range(3))):
        return natural
    return tuple(math.gcd(chunk_shape[i], convo_o_shape[i]) for i in range(3))


# ----------------------------------------------------------- batch_scheme tuning

def tune_batch_scheme(
    *,
    n_active_peak: int,
    nimperpix: int,
    npixpersuper: int,
    npoints: tuple,
    convo_o_shape: tuple,
    chunksum_i_shape: tuple,
    chunksum_readout_shape: tuple,
    twindow_max: int,
    response_shape: tuple,
    gpu_bytes: int,
    starting: tuple = em.TRED_BATCH_SCHEME,
) -> tuple[list[int], dict[str, int], str | None]:
    """Pick `[batch_scheme[0], batch_scheme[1]]` so every tunable stage
    fits in ``gpu_bytes * 0.85``.

    Each stage is sized independently — the scheduler frees a stage's
    buffer before the next allocates — so we tune each tunable stage in
    turn (effq/chunksum_q via batch_scheme[0], convo via
    batch_scheme[1]) regardless of which one happens to be the overall
    peak. The only stage with no per-event knob is `chunksum_readout`;
    that surfaces as an advisory if it ends up over budget.

    Returns ``(batch_scheme, stage_bytes_at_picked, advisory_or_none)``.
    """
    budget = int(gpu_bytes * em.GPU_USABLE_FRACTION)
    b0, b1 = int(starting[0]), int(starting[1])

    ntickperslice = int(npoints) if False else em.TRED_NTICKPERSLICE  # placeholder
    # Pull ntickperslice from the chunk_shape implied by chunksum_i_shape and
    # convo_o_shape if available; otherwise default. For tuning purposes
    # the value passed in by the caller's npoints arg suffices since
    # chunk_shape[2] = ntickperslice is rarely overridden.
    def stage_at(b0_: int, b1_: int) -> dict[str, int]:
        return em.stage_bytes(
            n_active_pixels=n_active_peak,
            nimperpix=nimperpix,
            npixpersuper=npixpersuper,
            ntickperslice=em.TRED_NTICKPERSLICE,   # caller overrides via skill template
            npoints=npoints,
            convo_o_shape=convo_o_shape,
            chunksum_i_shape=chunksum_i_shape,
            chunksum_readout_shape=chunksum_readout_shape,
            twindow_max=twindow_max,
            batch_scheme=(b0_, b1_),
            response_shape=response_shape,
        )

    # Compute the largest b0 and b1 that keep each stage within the GPU budget,
    # then set each to its maximum — growing up from the starting value when the
    # GPU has capacity to spare, or shrinking down when it doesn't.
    #
    #   (a) effq and chunksum_q both ∝ b0 → b0_max = budget // bytes_per_b0_unit
    #       (effq is typically the binding stage; take max of both to be safe)
    #   (b) convo peak = b1 × prod(convo_o_shape) × 64 B → b1_max = budget // that
    #       (4 complex128 buffers coexist at the FFT product step = 64 B/elem)
    #   (c) b1 ≤ b0 (convo loop is *inside* the raster loop — correctness constraint)
    sb = stage_at(b0, b1)
    # bytes per unit of b0 from the binding b0-proportional stage (effq vs chunksum_q)
    per_b0 = max(sb["effq"], sb["chunksum_q"]) // max(1, b0)
    b0_max = max(1, budget // max(1, per_b0)) if per_b0 > 0 else b0

    prod_convo = 1
    for v in convo_o_shape:
        prod_convo *= int(v)
    # complex128 (16 B/elem) × 4 buffers (meas accum, zero_pad output, fftn output, product) = 64 B/elem
    b1_max = max(1, budget // max(1, prod_convo * 64))

    b0 = b0_max              # fill GPU budget (grows up from starting value if room exists)
    # b1 ≤ b0 is enforced by TRED's runtime: the convo batch loop runs *inside*
    # the raster batch loop, so any b1 > b0 is silently capped to b0 and wastes
    # nothing but also gains nothing.  We clamp here so the reported value is honest.
    b1 = min(b1_max, b0)

    sb = stage_at(b0, b1)

    # chunksum_readout has no knob the agent can tune; surface as advisory.
    if sb["chunksum_readout"] > budget:
        adv = (
            f"chunksum_readout = (N_active + response[0]) * ceil(response[1]/nimperpix) * "
            f"twindow_max * 4 = {sb['chunksum_readout']/1024**3:.2f} GB > "
            f"budget {budget/1024**3:.2f} GB. No allowed_field reduces "
            f"this stage (twindow_max must cover the physics window). "
            f"Escalate: bigger GPU, or split events upstream."
        )
        return [b0, b1], sb, adv

    # Sanity: any other over-budget stages after tuning?
    over = [k for k, v in sb.items() if v > budget]
    if over:
        return [b0, b1], sb, (
            f"stages still over budget after tuning: "
            + ", ".join(f"{k}={sb[k]/1024**3:.2f}GB" for k in over)
            + f" (budget {budget/1024**3:.2f} GB)."
        )

    return [b0, b1], sb, None


# ----------------------------------------------------------- per-stage analysis

# Each stage entry: how it scales, which allowed_field tunes it, and
# what trade-off matters. Used both for the YAML header and the JSON
# report so the LLM/user sees the same story in both surfaces.
STAGE_INFO = {
    "effq": {
        "description": "raster output qblock (float64)",
        "scaling": (
            "∝ batch_scheme[0] · nimpsuper² · n_t_effq · prod(npoints), where "
            "nimpsuper = npixpersuper·nimperpix and "
            "n_t_effq = N_T_STEP_MAX + 2·K_SIGMA·SIGMA_DL_TICKS (DL box = step + diffusion)"
        ),
        "knob": "batch_scheme[0]",
        "tunable": True,
    },
    "chunksum_q": {
        "description": "chunksum on qblock (float64; DL axis collapses to ntickperslice per chunk → smaller than effq)",
        "scaling": "∝ batch_scheme[0] · nimpsuper² · ntickperslice · prod(npoints)",
        "knob": "batch_scheme[0]",
        "tunable": True,
    },
    "convo": {
        "description": "LacedConvo iblock (complex128, 16 B/elem)",
        "scaling": "∝ batch_scheme[1] · prod(convo_o_shape) × 64 B  (4 × complex128 buffers at FFT product step; zero_pad is per-lane after de-interlacing)",
        "knob": (
            "batch_scheme[1] — lower b1 to reduce peak (larger b1 = MORE memory). "
            "HARD CEILING: b1 > batch_scheme[0] has no effect — TRED's convo loop "
            "runs inside the raster loop, so the runtime caps b1 to b0 silently."
        ),
        "tunable": True,
    },
    "chunksum_i": {
        "description": "post-convo ChunkSum (float32)",
        "scaling": "∝ N_active · prod(chunksum_i_shape)",
        "knob": "chunksum_i_shape (must divide chunk_shape and convo_o_shape)",
        "tunable": True,
    },
    "chunksum_readout": {
        "description": "final readout currents (float32)",
        "scaling": "∝ (N_active + response[0]) · ceil(response[1]/nimperpix) · twindow_max",
        "knob": "NONE — twindow_max must cover the physics window; "
                "no allowed_field reduces this stage",
        "tunable": False,
    },
}


def _fmt_bytes(n: int) -> str:
    return f"{n:>14,} B  ({n/1024**3:7.3f} GB)"


def stage_suggestions(
    sb: dict[str, int],
    *,
    budget: int,
    cfg: dict[str, Any],
    n_active_peak: int,
    convo_o_shape: tuple,
    chunksum_i_shape: tuple,
    response_shape: tuple,
    twindow_max: int,
) -> dict[str, str]:
    """One human-readable suggestion per stage, indexed by stage name.

    Reports the verdict (fits / over) and the specific knob change that
    would address it. Always emitted for every stage so the user sees
    what each stage can (or cannot) be tuned with.
    """
    out: dict[str, str] = {}
    b0, b1 = int(cfg["batch_scheme"][0]), int(cfg["batch_scheme"][1])

    # effq / chunksum_q: same knob (batch_scheme[0]).
    for stage in ("effq", "chunksum_q"):
        v = sb[stage]
        verdict = "fits" if v <= budget else f"OVER by {(v-budget)/1024**3:.2f} GB"
        if v <= budget:
            out[stage] = f"{verdict}; tune batch_scheme[0] (current={b0})"
        else:
            per_b0 = v // max(1, b0)
            new_b0 = max(1, budget // max(1, per_b0))
            out[stage] = (f"{verdict}; reduce batch_scheme[0] from {b0} → {new_b0} "
                          f"to fit ({(per_b0*new_b0)/1024**3:.2f} GB).")

    # convo: tune batch_scheme[1]; peak = b1 × prod(convo_o_shape) × 64 B.
    v = sb["convo"]
    verdict = "fits" if v <= budget else f"OVER by {(v-budget)/1024**3:.2f} GB"
    prod_c = 1
    for x in convo_o_shape:
        prod_c *= int(x)
    if v <= budget:
        out["convo"] = (f"{verdict}; tune batch_scheme[1] (current={b1}; "
                        f"larger b1 = more memory)")
    else:
        b1_max = max(1, budget // max(1, prod_c * 64))
        out["convo"] = (f"{verdict}; reduce batch_scheme[1] from {b1} → {b1_max} "
                        f"(peak = b1 × prod(convo_o_shape) × 64 B; "
                        f"b1={b1_max} → {b1_max * prod_c * 64 / 1024**3:.3f} GB ≤ budget).")

    # chunksum_i: halve chunksum_i_shape[2].
    v = sb["chunksum_i"]
    verdict = "fits" if v <= budget else f"OVER by {(v-budget)/1024**3:.2f} GB"
    if v <= budget:
        out["chunksum_i"] = (f"{verdict}; chunksum_i_shape={list(chunksum_i_shape)} "
                             f"(must divide chunk_shape and convo_o_shape)")
    else:
        cur = list(chunksum_i_shape)
        if cur[2] % 2 == 0 and cur[2] // 2 > 0:
            new_shape = [cur[0], cur[1], cur[2] // 2]
            out["chunksum_i"] = (
                f"{verdict}; halve chunksum_i_shape[2] from {cur[2]} → "
                f"{cur[2]//2}: chunksum_i_shape = {new_shape} "
                f"(verify with validate_shapes.py)."
            )
        else:
            out["chunksum_i"] = (
                f"{verdict}; no obvious smaller divisor of chunk_shape and "
                f"convo_o_shape with integer halving — pick a smaller divisor "
                f"manually and re-validate."
            )

    # chunksum_readout: untunable. The only way to reduce is to shrink
    # N_active (i.e. partition events upstream) or grow the GPU.
    v = sb["chunksum_readout"]
    verdict = "fits" if v <= budget else f"OVER by {(v-budget)/1024**3:.2f} GB"
    # Solve for the largest N_active that fits at the same response/twindow.
    per_pixel = int(response_shape[1]) * int(twindow_max) * 4
    overhead = int(response_shape[0])
    n_max = max(0, budget // max(1, per_pixel) - overhead)
    if v <= budget:
        out["chunksum_readout"] = (
            f"{verdict}; data-bound — no allowed_field reduces this stage. "
            f"Headroom: holds up to N_active≈{n_max:,} "
            f"(current peak {n_active_peak:,})."
        )
    else:
        out["chunksum_readout"] = (
            f"{verdict}; UNTUNABLE via config. Options: (a) bigger GPU; "
            f"(b) filter events to N_active≤{n_max:,} upstream "
            f"(current peak {n_active_peak:,}); (c) split events spatially "
            f"before passing to TRED. Do NOT reduce twindow_max — it "
            f"sizes the physics window."
        )

    return out


# ----------------------------------------------------------- main


def yaml_dump_with_header(cfg: dict[str, Any], header_lines: list[str]) -> str:
    body = yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None)
    # Inject inline unit comments next to the noise / threshold lines so
    # that a quick read can't misinterpret them as electron-volts (a
    # Haiku-style transcription bug we've seen).
    annotations = {
        # Strong, unmistakable units: a low-effort LLM that scans the
        # YAML must not be able to confuse `ke-` (kilo-electrons of
        # CHARGE) with `keV` (kilo-electron-volts of ENERGY).
        "uncorr_noise:": "  # kilo-electrons of CHARGE (NOT keV/energy). CLI e- / 1000.",
        "thres_noise:":  "  # kilo-electrons of CHARGE (NOT keV/energy). CLI e- / 1000.",
        "reset_noise:":  "  # kilo-electrons of CHARGE (NOT keV/energy). CLI e- / 1000.",
        "threshold:":    "  # electrons of CHARGE (graph_effq.py:706 reads this in e-)",
        "lifetime:":     "  # ms (graph_effq.py:705 reads this and converts to us)",
    }
    annotated_lines = []
    for line in body.splitlines():
        suffix = ""
        for prefix, note in annotations.items():
            if line.startswith(prefix):
                suffix = note
                break
        annotated_lines.append(line + suffix)
    body = "\n".join(annotated_lines) + "\n"
    return "".join(f"# {l}\n" for l in header_lines) + "\n" + body


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="in_path", required=True, type=Path)
    # All path arguments below are optional — the helper auto-discovers
    # them by walking up from --in and content-sniffing yaml files.
    # Pass any to override the auto-discovery.
    p.add_argument("--module-yaml", default=None, type=Path,
                   help="detector module YAML (auto-discovered from input dir "
                        "if not given)")
    p.add_argument("--tile-yaml", default=None, type=Path,
                   help="tile-layout YAML (auto-discovered)")
    p.add_argument("--geometry-dir", default=None, type=Path,
                   help="geometry-YAML search directory (overrides the walk-up "
                        "from --in)")
    p.add_argument("--response", default=None, type=Path,
                   help="response NPZ (must contain npath, time_tick, "
                        "drift_length, bin_size, response). Auto-discovered "
                        "from --in's parent dir if not given.")
    p.add_argument("--gpu-bytes", type=int, default=None,
                   help="per-GPU available bytes. If unset, the helper "
                        "auto-detects via pynvml → nvidia-smi → torch "
                        "(use --gpu-bytes 0 to force device=cpu and skip "
                        "memory tuning)")

    # Noise — user thinks in electrons; YAML stores ke-.
    p.add_argument("--uncorr-noise", type=float, default=None,
                   help="uncorrelated noise sigma in electrons (becomes "
                        "uncorr_noise = e/1000 in YAML, ke-)")
    p.add_argument("--thres-noise", type=float, default=None,
                   help="threshold/discriminator noise sigma in electrons "
                        "(becomes thres_noise in ke-)")
    p.add_argument("--reset-noise", type=float, default=None,
                   help="reset noise sigma in electrons (becomes "
                        "reset_noise in ke-)")
    p.add_argument("--threshold", type=float, default=None,
                   help="hit threshold in electrons (graph_effq.py:706 — "
                        "e-, NOT ke-)")
    p.add_argument("--lifetime", type=float, default=None,
                   help="electron lifetime in us (graph_effq.py:705 reads "
                        "this in ms; recommender writes ms = us * 1e-3 "
                        "for compatibility)")
    p.add_argument("--device", default=None, choices=("cuda", "cpu"),
                   help="device override (default: cuda if --gpu-bytes>0, "
                        "else cpu)")

    p.add_argument("--config", type=Path, default=None,
                   help="user override YAML; keys here win over derived ones")
    p.add_argument("--event-list", type=str, default=None,
                   help="comma-separated event IDs to write into "
                        "`event_list:` (overrides the auto-filtered list)")
    p.add_argument("--output", type=Path, default=None,
                   help="output config YAML path (default: stdout)")
    p.add_argument("--report", type=Path, default=None,
                   help="optional JSON report with derivation details")

    args = p.parse_args(argv)

    # 0. GPU auto-detect when --gpu-bytes wasn't given.
    gpu_source: str | None = None
    if args.gpu_bytes is None:
        detected, gpu_source = detect_gpu_bytes()
        if detected is not None:
            args.gpu_bytes = detected
            print(f"[recommend_config] auto-detected GPU memory: "
                  f"{detected/1024**3:.2f} GB (via {gpu_source})",
                  file=sys.stderr)
        else:
            print("[recommend_config] no GPU detected (pynvml / nvidia-smi / "
                  "torch all unavailable). Skipping memory tuning. Pass "
                  "--gpu-bytes N to override or --gpu-bytes 0 to force CPU.",
                  file=sys.stderr)

    # 0b. Auto-discover paths the user didn't pass explicitly.
    args.module_yaml, args.tile_yaml, geom_source = discover_geometry(
        args.in_path, args.geometry_dir, args.module_yaml, args.tile_yaml,
    )
    if geom_source != "user-specified":
        print(f"[recommend_config] auto-discovered geometry in {geom_source}:",
              file=sys.stderr)
        print(f"  module-yaml = {args.module_yaml}", file=sys.stderr)
        print(f"  tile-yaml   = {args.tile_yaml}", file=sys.stderr)
    args.response = discover_response(args.in_path, args.response)
    if "--response" not in (sys.argv if argv is None else argv):
        print(f"[recommend_config] auto-discovered response: {args.response}",
              file=sys.stderr)

    # 1. Response.
    resp = load_response_npz(args.response)
    nimperpix = resp["npath"]

    # 2. Geometry + segments.
    borders, pitch = em.parse_tpc_borders(args.module_yaml, args.tile_yaml)
    events_in, seg_warnings = em.load_segments(args.in_path, event_id=None)

    # 3. Per-event peak active pixels (re-uses estimate_memory's voxel-set).
    # We keep the full per-event N_active so the next step can decide
    # which events fit the chunksum_readout budget and emit an
    # `event_list:` for the rest.
    per_event_n_active: dict[str, int] = {}
    peak_n_active = 0
    peak_event_id = None
    for eid, rows in events_in.items():
        n_active, _ = em.per_event_active_pixels(rows, borders, pitch)
        per_event_n_active[eid] = n_active
        if n_active > peak_n_active:
            peak_n_active = n_active
            peak_event_id = eid

    # 4. Shape derivation.
    user_overrides = yaml.safe_load(args.config.read_text()) if args.config else {}
    user_overrides = user_overrides or {}

    npixpersuper = int(user_overrides.get("npixpersuper", em.TRED_NPIXPERSUPER))
    ntickperslice = int(user_overrides.get("ntickperslice", em.TRED_NTICKPERSLICE))
    npoints = tuple(user_overrides.get("npoints", em.TRED_NPOINTS))
    twindow_max = int(user_overrides.get("twindow_max", em.TRED_TWINDOW_MAX))

    derived = derive_shapes(
        nimperpix=nimperpix,
        response_shape=resp["response_shape"],
        npixpersuper=npixpersuper,
        ntickperslice=ntickperslice,
    )

    # User overrides win over derived shapes. If the user overrides
    # convo_o_shape but NOT chunksum_i_shape, we re-derive
    # chunksum_i_shape to remain a divisor of the new convo_o_shape (the
    # gcd-derived value from the derive_shapes call may not divide a
    # user-overridden convo_o_shape and would fail _validate_shapes).
    convo_o_shape = list(user_overrides.get("convo_o_shape", derived["convo_o_shape"]))
    if "chunksum_i_shape" in user_overrides:
        chunksum_i_shape = list(user_overrides["chunksum_i_shape"])
    else:
        chunksum_i_shape = list(pick_chunksum_i_shape(
            derived["chunk_shape"],
            tuple(convo_o_shape),
            npixpersuper,
            ntickperslice,
        ))
    chunksum_readout_shape = list(user_overrides.get(
        "chunksum_readout_shape", derived["chunksum_readout_shape"]))
    # Make sure twindow_max stays divisible by chunksum_readout_shape[-1].
    ro_t = int(chunksum_readout_shape[-1])
    if twindow_max % ro_t:
        twindow_max = ((twindow_max + ro_t - 1) // ro_t) * ro_t

    # 5. Validate shapes (mirrors tred._validate_shapes).
    shape_errors = vs.validate_config({
        "convo_o_shape": convo_o_shape,
        "chunksum_i_shape": chunksum_i_shape,
        "chunksum_readout_shape": chunksum_readout_shape,
        "twindow_max": twindow_max,
        "npixpersuper": npixpersuper,
        "ntickperslice": ntickperslice,
        "nimperpix": nimperpix,
    })
    if shape_errors:
        sys.stderr.write("ERROR: derived shapes failed _validate_shapes:\n")
        for e in shape_errors:
            sys.stderr.write(f"  - {e}\n")
        return 2

    # 6. batch_scheme tuning.
    advisory: str | None = None
    starting_bs = tuple(user_overrides.get("batch_scheme", em.TRED_BATCH_SCHEME))
    if args.gpu_bytes is not None and args.gpu_bytes > 0:
        batch_scheme, peak_stage_bytes, advisory = tune_batch_scheme(
            n_active_peak=peak_n_active,
            nimperpix=nimperpix,
            npixpersuper=npixpersuper,
            npoints=npoints,
            convo_o_shape=tuple(convo_o_shape),
            chunksum_i_shape=tuple(chunksum_i_shape),
            chunksum_readout_shape=tuple(chunksum_readout_shape),
            twindow_max=twindow_max,
            response_shape=resp["response_shape"],
            gpu_bytes=args.gpu_bytes,
            starting=starting_bs,
        )
    else:
        batch_scheme = list(starting_bs)
        peak_stage_bytes = em.stage_bytes(
            n_active_pixels=peak_n_active,
            nimperpix=nimperpix,
            npixpersuper=npixpersuper,
            npoints=npoints,
            convo_o_shape=tuple(convo_o_shape),
            chunksum_i_shape=tuple(chunksum_i_shape),
            chunksum_readout_shape=tuple(chunksum_readout_shape),
            twindow_max=twindow_max,
            batch_scheme=tuple(batch_scheme),
            response_shape=resp["response_shape"],
        )

    # 7. Compose YAML.
    if args.device is not None:
        device = args.device
    elif args.gpu_bytes and args.gpu_bytes > 0:
        device = "cuda"
    else:
        device = "cpu"

    cfg: dict[str, Any] = {
        "module_yaml": str(args.module_yaml),
        "tile_yaml": str(args.tile_yaml),
        "response_path": str(args.response),
        "device": device,
    }

    # Noise — user CLI in e-, YAML in ke- (per TRED's noise model).
    if args.uncorr_noise is not None:
        cfg["uncorr_noise"] = float(args.uncorr_noise) / 1000.0
    if args.thres_noise is not None:
        cfg["thres_noise"] = float(args.thres_noise) / 1000.0
    if args.reset_noise is not None:
        cfg["reset_noise"] = float(args.reset_noise) / 1000.0

    # Threshold — electrons (graph_effq.py:706).
    if args.threshold is not None:
        cfg["threshold"] = float(args.threshold)

    # Lifetime — TRED reads as ms (graph_effq.py:705 multiplies by ms/us).
    # The user-facing CLI is in us; we write ms = us * 1e-3 so TRED ends up
    # with the right value internally.
    if args.lifetime is not None:
        cfg["lifetime"] = float(args.lifetime) * 1e-3

    cfg.update({
        "convo_o_shape": convo_o_shape,
        "chunksum_i_shape": chunksum_i_shape,
        "chunksum_readout_shape": chunksum_readout_shape,
        "twindow_max": int(twindow_max),
        "npixpersuper": npixpersuper,
        "ntickperslice": ntickperslice,
        "batch_scheme": [int(batch_scheme[0]), int(batch_scheme[1])],
    })

    # Pass through any other user override that's a top-level TRED config key.
    PASSTHROUGH = {
        "drtoa", "tspace", "old_geo_config", "fluctuate", "const_recomb",
        "save_waveform", "effq_out_nt", "benchmark_each_stage",
        "record_op_w_max_mem", "event_list", "npoints",
    }
    for k in PASSTHROUGH:
        if k in user_overrides:
            cfg[k] = user_overrides[k]

    # Auto-populate `event_list` so the rendered config processes only
    # events whose chunksum_readout fits the GPU budget. TRED filters
    # via `event_list` at runtime (graph_effq.py: see the
    # `int(labels[0,0]) not in event_list` skip in runit's inner loop)
    # — there is NO `--event-id` CLI flag on `tred fullsim`. The LLM
    # must NOT invent one; trust this list instead.
    auto_event_filter_summary: dict[str, Any] = {
        "applied": False,
        "n_events_total": len(per_event_n_active),
        "n_events_fitting": len(per_event_n_active),
        "n_events_excluded": 0,
        "max_n_active_for_fit": None,
    }
    if args.event_list is not None:
        # User-supplied list wins over auto-filter and any user_overrides.
        ids = [s.strip() for s in args.event_list.split(",") if s.strip()]
        cfg["event_list"] = [int(s) for s in ids]
        auto_event_filter_summary["applied"] = True
        auto_event_filter_summary["source"] = "user --event-list"
        auto_event_filter_summary["n_events_fitting"] = len(ids)
        auto_event_filter_summary["n_events_excluded"] = (
            len(per_event_n_active) - len(ids))
    elif "event_list" in user_overrides:
        # User's --config already pinned event_list; don't override.
        pass
    elif args.gpu_bytes and args.gpu_bytes > 0 and per_event_n_active:
        budget = int(args.gpu_bytes * em.GPU_USABLE_FRACTION)
        per_pixel_readout = (int(resp["response_shape"][1])
                              * int(twindow_max) * 4)
        overhead_readout = int(resp["response_shape"][0])
        max_n_active = max(0, budget // max(1, per_pixel_readout) - overhead_readout)
        fits = sorted(int(eid) for eid, n in per_event_n_active.items()
                      if n <= max_n_active)
        excluded = sorted(int(eid) for eid, n in per_event_n_active.items()
                          if n > max_n_active)
        auto_event_filter_summary["max_n_active_for_fit"] = int(max_n_active)
        if excluded:
            cfg["event_list"] = fits
            auto_event_filter_summary["applied"] = True
            auto_event_filter_summary["source"] = "auto (chunksum_readout budget)"
            auto_event_filter_summary["n_events_fitting"] = len(fits)
            auto_event_filter_summary["n_events_excluded"] = len(excluded)
            auto_event_filter_summary["excluded_event_ids"] = excluded[:50]

    # Compute per-stage suggestions only when we have a budget.
    if args.gpu_bytes is not None and args.gpu_bytes > 0:
        budget_bytes = int(args.gpu_bytes * em.GPU_USABLE_FRACTION)
        suggestions = stage_suggestions(
            peak_stage_bytes,
            budget=budget_bytes,
            cfg={"batch_scheme": batch_scheme},
            n_active_peak=peak_n_active,
            convo_o_shape=tuple(convo_o_shape),
            chunksum_i_shape=tuple(chunksum_i_shape),
            response_shape=resp["response_shape"],
            twindow_max=twindow_max,
        )
    else:
        suggestions = {}

    # Per-lane convo target (interlaced). lacing for spatial = nimperpix.
    pl_signal = (npixpersuper, npixpersuper,
                 ntickperslice)
    pl_response = (resp["response_shape"][0] // nimperpix,
                   resp["response_shape"][1] // nimperpix,
                   resp["response_shape"][2])
    pl_target = tuple(pl_signal[i] + pl_response[i] - 1 for i in range(3))

    header = [
        "Auto-generated by skills/tred/scripts/recommend_config.py",
        f"Source HDF5: {args.in_path}",
        f"Module YAML: {args.module_yaml}",
        f"Tile YAML:   {args.tile_yaml}",
        f"Response:    {args.response}",
        f"Peak N_active per (TPC,batch): {peak_n_active:,} (event {peak_event_id})",
        f"GPU budget: "
        + (f"{args.gpu_bytes/1024**3:.2f} GB"
           + (f" (auto-detected via {gpu_source})" if gpu_source else "")
           if args.gpu_bytes else "n/a"),
        "",
        "Interlaced convo (LacedConvo, lacing = (nimperpix, nimperpix, 1)):",
        f"  chunk_shape:               "
        f"({npixpersuper*nimperpix}, {npixpersuper*nimperpix}, {ntickperslice})",
        f"  response.shape (raw):      {resp['response_shape_raw']}",
        f"  response.shape (effective, post-ndlarsim quadrant_copy): "
        f"{resp['response_shape']}",
        f"  per-lane signal (pixels):  ({pl_signal[0]}, {pl_signal[1]}, {pl_signal[2]})",
        f"  per-lane response (pixels):({pl_response[0]}, {pl_response[1]}, {pl_response[2]})",
        f"  per-lane target = signal + response - 1 = "
        f"({pl_target[0]}, {pl_target[1]}, {pl_target[2]})",
        f"  convo_o_shape = per-lane FFT size (cost-optimal 5-smooth >= per-lane target): {convo_o_shape}",
        "",
        "Per-stage analysis (memory + tunable knob + verdict against budget):",
    ]
    for stage, info in STAGE_INFO.items():
        b = peak_stage_bytes[stage]
        header.append("")
        header.append(f"  [{stage}] {info['description']}")
        header.append(f"    bytes:   {_fmt_bytes(b)}")
        header.append(f"    scaling: {info['scaling']}")
        header.append(f"    knob:    {info['knob']}")
        if stage in suggestions:
            header.append(f"    {suggestions[stage]}")
    if advisory:
        header.append("")
        header.append("ADVISORY: " + advisory)

    if auto_event_filter_summary["applied"]:
        header.append("")
        header.append("Event filter "
                      f"({auto_event_filter_summary.get('source', 'auto')}): "
                      f"keeping {auto_event_filter_summary['n_events_fitting']} of "
                      f"{auto_event_filter_summary['n_events_total']} events "
                      f"(excluding {auto_event_filter_summary['n_events_excluded']} "
                      f"with N_active > "
                      f"{auto_event_filter_summary.get('max_n_active_for_fit', 'budget')}).")
        header.append(
            "  TRED filters via `event_list:` in the YAML — there is NO "
            "`--event-id` flag on `tred fullsim`. Run the YAML as-is.")

    out_text = yaml_dump_with_header(cfg, header)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(out_text)
    else:
        sys.stdout.write(out_text)

    # Print an actionable "now run TRED with this config" hint on
    # stderr so an LLM reading the helper's output can copy-paste
    # without consulting other docs.
    config_arg = (str(args.output) if args.output is not None
                  else "<config.yaml>  # (re-run with --output to save)")
    output_npz_default = "workspaces/runs/tred/output.npz"
    run_cmd = (
        f"uv run --project workspaces/packages/tred tred "
        f"-c {config_arg} fullsim -i {args.in_path} -o {output_npz_default}"
    )
    print(f"\n[recommend_config] config written"
          + (f" to {args.output}" if args.output else " to stdout") + ".",
          file=sys.stderr)
    print("[recommend_config] To run TRED with this config (NO extra flags;"
          " event filtering is via event_list: in the YAML):",
          file=sys.stderr)
    print(f"  {run_cmd}", file=sys.stderr)
    if auto_event_filter_summary["applied"]:
        print(f"[recommend_config] event_list auto-populated: "
              f"{auto_event_filter_summary['n_events_fitting']} of "
              f"{auto_event_filter_summary['n_events_total']} events "
              f"will be processed "
              f"({auto_event_filter_summary['n_events_excluded']} excluded "
              f"because chunksum_readout > GPU budget).",
              file=sys.stderr)
    if advisory:
        print("[recommend_config] NOTE: chunksum_readout overruns budget for "
              "some events; they have been excluded via event_list:. To run "
              "all events, use a bigger GPU.",
              file=sys.stderr)
    # Final reminders for LLMs that may otherwise drift to ad-hoc
    # tool-use or misread the YAML when narrating to the user. Match
    # SKILL.md "Rules for LLMs".
    print("[recommend_config] Reminder: copy the run command above "
          "verbatim. Do NOT add --event-id / --event / any other flag "
          "to `tred fullsim` — event filtering is in the YAML.",
          file=sys.stderr)
    if any(args.__dict__.get(f"{k}_noise") is not None
           for k in ("uncorr", "thres", "reset")):
        print("[recommend_config] Reminder: noise values in the YAML are "
              "kilo-electrons of CHARGE (ke-), NOT keV (kilo-electron-volts "
              "of energy). Do not narrate them as 'keV' to the user.",
              file=sys.stderr)

    # 8. Optional JSON report.
    if args.report is not None:
        report = {
            "input_path": str(args.in_path),
            "module_yaml": str(args.module_yaml),
            "tile_yaml": str(args.tile_yaml),
            "response_path": str(args.response),
            "response": {
                "shape_raw": list(resp["response_shape_raw"]),
                "shape_effective": list(resp["response_shape"]),
                "npath_nimperpix": int(nimperpix),
                "time_tick_us": resp["time_tick"],
                "drift_length_cm": resp["drift_length"],
                "bin_size_cm": resp["bin_size"],
            },
            "peak_n_active_pixels": int(peak_n_active),
            "peak_event_id": peak_event_id,
            "n_events": len(events_in),
            "n_tpcs": int(borders.shape[0]),
            "pitch_cm": float(pitch),
            "derived": derived,
            "rendered_config": cfg,
            "stage_bytes_at_peak": peak_stage_bytes,
            "stage_info": STAGE_INFO,
            "stage_suggestions": suggestions,
            "advisory": advisory,
            "warnings": seg_warnings,
            # GPU budget the tuning was done against (None when no GPU /
            # forced CPU); plus the usable fraction the recommender
            # applies. Surfaced so the agent can quote concrete numbers
            # to the user without re-deriving them.
            "gpu_bytes": int(args.gpu_bytes) if args.gpu_bytes else None,
            "gpu_source": gpu_source,
            "gpu_usable_fraction": float(em.GPU_USABLE_FRACTION),
            "budget_bytes": (int(args.gpu_bytes * em.GPU_USABLE_FRACTION)
                              if args.gpu_bytes else None),
            "auto_event_filter": auto_event_filter_summary,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2))

    return 0 if advisory is None else 0


if __name__ == "__main__":
    sys.exit(main())
