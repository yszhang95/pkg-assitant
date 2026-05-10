#!/usr/bin/env python3
"""TRED stage-aware GPU memory estimator (preflight).

Estimates the per-event peak GPU memory of a TRED ``fullsim`` run by
reasoning about the five staged tensors that drive the upstream pipeline:

    effq               raster output qblock           (torch.float64)
    chunksum_q         signal block after ChunkSum    (torch.float64)
    convo              LacedConvo output iblock       (complex128 peak)
    chunksum_i         post-convo ChunkSum            (torch.float32)
    chunksum_readout   final readout currents         (torch.float32)

The peak is the max across stages. Each event's peak is reported with a
breakdown and (when ``--gpu-bytes`` is given) actionable recommendations
that target the existing skill ``allowed_fields`` so the agent can pipe
them into ``apply_suggestion``.

The helper is **torch-free** — engine venvs without torch can run it.
Where it would otherwise call upstream tools, it mirrors them with a
citation:

  * Steps schema column convention from
    ``tred.loaders.steps_from_ndh5._dkeys`` —
    ``workspaces/packages/tred/src/tred/loaders.py:182-216``.
  * Geometry / TPC-borders construction mirrored from
    ``tred.io_nd.simple_geo_parser`` —
    ``workspaces/packages/tred/src/tred/io_nd.py:21-101``
    (we drop the final ``torch.tensor`` wrap and the
    ``old_geo_config=False`` branch — TRED's default is True at
    ``graph_effq.py:715``).
  * Default knob values from ``tred.plots.graph_effq`` module-level
    globals (``graph_effq.py:42-75``).

CLI
---

    estimate_memory.py --in <hdf5> --out <json>
                       --module-yaml <path> --tile-yaml <path>
                       [--config <rendered_yaml>]
                       [--response <npz>]
                       [--gpu-bytes N]
                       [--batch-size N]
                       [--event-id ID]

See ``skills/tred/SKILL.md`` for the output schema.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml


# Unit constants — match tred.units.{mm, cm} (base unit = mm; cm = 10 mm).
# We express factors as ratios so callers reading mm-valued YAMLs can do
# `value_mm * MM_OVER_CM` to get cm.
MM = 1.0
CM = 10.0
MM_OVER_CM = MM / CM   # 0.1 — matches `tile_layout['pixel_pitch'] * mm / cm`


# ---------------------------------------------------------------- upstream literals
# These mirror the literal values inside tred.plots.graph_effq — NOT a
# default the skill imposes. They're used only when the user's config
# omits a key, so the estimator can compute the same number TRED would
# at runtime. Keep in sync with upstream:
#
#   * Module-level globals at lines 42-75 (nimperpix, npixpersuper,
#     ntickperslice, convo_o_shape, chunksum_i_shape,
#     chunksum_readout_shape, twindow_max).
#   * `config.get(...)` second-arg literals at lines 716-725
#     (npoints, batch_scheme).
#
# The skill's rendered config.yaml does NOT include these — TRED applies
# its own values when the user's YAML omits them.
TRED_NIMPERPIX = 10                           # graph_effq.py:53
TRED_NPIXPERSUPER = 4                         # graph_effq.py:71
TRED_NTICKPERSLICE = 32                       # graph_effq.py:72
TRED_NPOINTS = (2, 2, 2)                      # graph_effq.py:719
TRED_CONVO_O_SHAPE = (4, 4, 2048)             # graph_effq.py:716
TRED_CHUNKSUM_I_SHAPE = (4, 4, 32)            # graph_effq.py:724
TRED_CHUNKSUM_READOUT_SHAPE = (1, 1, 120)     # graph_effq.py:723
TRED_TWINDOW_MAX = 7200                       # graph_effq.py:725
TRED_BATCH_SCHEME = (100, 50)                 # graph_effq.py:718

# Diffusion sigma extent — empirical safety factor (3-sigma envelope).
K_SIGMA = 3
VDIM = 3   # (x, y, t) voxel dimension

# DL (drift/time) axis box-size proxies.
# The effq charge box along DL spans step_extent + 2*K_SIGMA*sigma_DL, where
#   - sigma_DL is the diffusion width in ticks along drift (longitudinal diffusion)
#   - step_extent is the step's DL length in ticks
# At 1.6 mm/us drift velocity and 0.05 us ticks, a 5 mm step spans
# ~62 ticks; user approximates max step extent as 50 ticks.
# Combined DL box = N_T_STEP_MAX + 2*K_SIGMA*SIGMA_DL_TICKS = 50+60 = 110 ticks,
# compared to ntickperslice = 32 used previously (a ~3.4× correction).
SIGMA_DL_TICKS = 10   # proxy for DL diffusion sigma in ticks
N_T_STEP_MAX = 50     # proxy for max step extent along DL in ticks (≈5 mm steps)

# 1 - VRAM_HEADROOM in core/planning/estimator.py:10 — kept inline.
GPU_USABLE_FRACTION = 0.85

# Outer-loop batch size hard-coded in tred.plots.graph_effq.runit at
# line 245: ``batch_size = 4096*8``. SortedLabelBatchSampler uses this
# to split a TPC's segments. Each outer batch produces one
# chunksum_readout call; its buffer is freed before the next call, so
# GPU peak is the MAX across (TPC, outer-batch) tuples, not the sum.
DEFAULT_OUTER_BATCH_SIZE = 4096 * 8


# Steps-schema column constant (cited from tred.loaders.steps_from_ndh5).
SEGMENTS_DATASET = "segments"
EVENT_ID_FIELD = "event_id"
STEP_FLOAT_FIELDS = (
    "x_start", "y_start", "z_start", "x_end", "y_end", "z_end",
)


# ---------------------------------------------------------------- geometry

def parse_tpc_borders(module_yaml: Path, tile_yaml: Path) -> tuple[np.ndarray, float]:
    """Numpy mirror of ``tred.io_nd.simple_geo_parser`` (lines 21-101).

    Only the ``old_version=True`` branch is implemented (the skill's
    default; ``graph_effq.py:715``).

    Returns
    -------
    borders : np.ndarray, shape (n_tpcs, 3, 2), units cm
        ``borders[i, 0, :]`` = (x_min, x_max) along the drift direction;
        ``borders[i, 1, :]`` = (y_min, y_max) transverse;
        ``borders[i, 2, :]`` = (z_min, z_max) transverse.
    pitch : float
        Pixel pitch in cm.
    """
    with open(module_yaml) as f:
        detprop = yaml.safe_load(f)
    with open(tile_yaml) as f:
        tile_layout = yaml.safe_load(f)

    pixel_pitch = tile_layout["pixel_pitch"] * MM_OVER_CM   # cm
    chip_channel = tile_layout["chip_channel_to_position"]

    zs = np.asarray([v[0] for v in chip_channel.values()]) * pixel_pitch
    ys = np.asarray([v[1] for v in chip_channel.values()]) * pixel_pitch
    tile_borders = np.zeros((2, 2))
    tile_borders[0] = [-(zs.max() + pixel_pitch) / 2, (zs.max() + pixel_pitch) / 2]
    tile_borders[1] = [-(ys.max() + pixel_pitch) / 2, (ys.max() + pixel_pitch) / 2]

    tile_indeces = tile_layout["tile_indeces"]
    tile_positions = tile_layout["tile_positions"]
    tile_orientations = tile_layout["tile_orientations"]
    tpc_ids = np.unique(np.asarray(list(tile_indeces.values()))[:, 0], axis=0)

    anodes: dict[int, list] = defaultdict(list)
    for tpc_id in tpc_ids:
        directions = []
        for tile, idx in tile_indeces.items():
            if idx[0] == tpc_id:
                anodes[int(tpc_id)].append(tile_positions[tile])
                directions.append(tile_orientations[tile][0])
        if len(set(directions)) != 1:
            raise ValueError(
                f"TPC {tpc_id}: tiles disagree on drift direction: {set(directions)}")

    drift_length = float(detprop["drift_length"])   # already cm in the playground YAML

    tpc_offsets = np.asarray(detprop["tpc_offsets"])
    n_modules = tpc_offsets.shape[0]
    n_anodes = tpc_ids.shape[0]
    borders = np.empty((n_modules * n_anodes, 3, 2), dtype=np.float64)

    for it, offset in enumerate(tpc_offsets):
        for ia, anode in enumerate(sorted(anodes.keys())):
            tiles = np.vstack(anodes[anode]) * MM_OVER_CM   # cm
            drift_direction = 1 if anode == 1 else -1
            z_border = (tiles[:, 2].min() + tile_borders[0][0] + offset[2],
                        tiles[:, 2].max() + tile_borders[0][1] + offset[2])
            y_border = (tiles[:, 1].min() + tile_borders[1][0] + offset[1],
                        tiles[:, 1].max() + tile_borders[1][1] + offset[1])
            x_border = (tiles[:, 0].min() + offset[0],
                        tiles[:, 0].max() + drift_length * drift_direction + offset[0])
            borders[it * n_anodes + ia] = (x_border, y_border, z_border)

    return borders, pixel_pitch


# ------------------------------------------------------------ active pixels

def _unique_pixels(y_pts: np.ndarray, z_pts: np.ndarray,
                   y_lo: float, z_lo: float, pitch: float) -> int:
    """Count unique pixel cells for a set of (y, z) endpoint pairs."""
    y_pix = np.floor((y_pts - y_lo) / pitch).astype(np.int64)
    z_pix = np.floor((z_pts - z_lo) / pitch).astype(np.int64)
    # Pack (y, z) into a single int64 for fast np.unique. The y_pix /
    # z_pix grids are bounded by tpc_extent_cm / pitch ≲ 10⁴, so
    # 32 bits per axis is plenty.
    keys = (y_pix << 32) | (z_pix & 0xFFFFFFFF)
    return int(np.unique(keys).size)


def per_event_active_pixels(
    seg_rows: dict,
    borders: np.ndarray,
    pitch: float,
    outer_batch_size: int = DEFAULT_OUTER_BATCH_SIZE,
) -> tuple[int, int]:
    """Peak unique pixels across (TPC, outer-batch) tuples for one event.

    Why MAX, not SUM: ``chunksum_readout(currents)`` is called once per
    (TPC, outer-batch) at the bottom of TRED's inner loop
    (``graph_effq.py:499``). Its buffer holds the deduplicated pixels
    for *that* call only — moved to the CPU-side ``waveforms`` dict and
    freed before the next call. GPU peak is therefore the worst single
    call, not the event-wide total. (An earlier version summed across
    TPCs and inflated by ~50× for multi-TPC neutrino events.)

    Within each TPC: round each (y_start, z_start) and (y_end, z_end)
    to a pixel cell at the configured pitch, dedupe, count. If a TPC
    has more than ``outer_batch_size`` segments
    (``tred.plots.graph_effq.runit:245`` hardcodes 4096*8 = 32768),
    split sequentially into outer batches and take the per-batch
    maximum within the TPC.

    Mirrors what TRED's ``concatenate_waveforms`` does at runtime via
    ``torch.unique(location[:, :-1], dim=0)``
    (``graph_effq.py:128-188``, specifically lines 145-146).

    ``seg_rows`` is a dict of column-name -> 1-D numpy array (length =
    n_segments for this event). Required keys: STEP_FLOAT_FIELDS.

    Returns ``(peak_n_active_pixels, n_tpcs_hit)``.
    """
    if seg_rows[STEP_FLOAT_FIELDS[0]].size == 0:
        return 0, 0

    xs = 0.5 * (seg_rows["x_start"] + seg_rows["x_end"])
    ys = 0.5 * (seg_rows["y_start"] + seg_rows["y_end"])
    zs = 0.5 * (seg_rows["z_start"] + seg_rows["z_end"])

    peak_pixels = 0
    n_tpcs_hit = 0
    for tpc_idx in range(borders.shape[0]):
        x_lo, x_hi = sorted(borders[tpc_idx, 0])
        y_lo, y_hi = sorted(borders[tpc_idx, 1])
        z_lo, z_hi = sorted(borders[tpc_idx, 2])
        mask = (xs >= x_lo) & (xs <= x_hi) \
             & (ys >= y_lo) & (ys <= y_hi) \
             & (zs >= z_lo) & (zs <= z_hi)
        if not np.any(mask):
            continue
        n_tpcs_hit += 1
        ys_t = seg_rows["y_start"][mask]
        ye_t = seg_rows["y_end"][mask]
        zs_t = seg_rows["z_start"][mask]
        ze_t = seg_rows["z_end"][mask]
        n_segs = ys_t.size

        if n_segs <= outer_batch_size:
            n_pix_tpc = _unique_pixels(
                np.concatenate([ys_t, ye_t]),
                np.concatenate([zs_t, ze_t]),
                y_lo, z_lo, pitch,
            )
        else:
            # SortedLabelBatchSampler chunks segments sequentially; the
            # exact ordering on disk vs. in memory may differ slightly,
            # but for a peak estimate the sequential split is
            # representative. Each chunk produces one chunksum_readout
            # call; we want the worst chunk.
            n_pix_tpc = 0
            for lo in range(0, n_segs, outer_batch_size):
                hi = min(lo + outer_batch_size, n_segs)
                chunk_pix = _unique_pixels(
                    np.concatenate([ys_t[lo:hi], ye_t[lo:hi]]),
                    np.concatenate([zs_t[lo:hi], ze_t[lo:hi]]),
                    y_lo, z_lo, pitch,
                )
                if chunk_pix > n_pix_tpc:
                    n_pix_tpc = chunk_pix

        if n_pix_tpc > peak_pixels:
            peak_pixels = n_pix_tpc

    return peak_pixels, n_tpcs_hit


# ------------------------------------------------------------ stage memory

def _prod(it) -> int:
    out = 1
    for x in it:
        out *= int(x)
    return out


def stage_bytes(
    n_active_pixels: int,
    *,
    nimperpix: int,
    npixpersuper: int,
    ntickperslice: int = TRED_NTICKPERSLICE,
    npoints: tuple,
    convo_o_shape: tuple,
    chunksum_i_shape: tuple,
    chunksum_readout_shape: tuple,   # currently unused in size formula
    twindow_max: int,
    batch_scheme: tuple,
    response_shape: tuple,
) -> dict[str, int]:
    """Per-stage byte counts; see ``graph_effq.py:235, 716-725, 738-747``.

    The batch-linear stages (effq, chunksum_q) scale with
    ``batch_scheme[0]`` (the raster-chunk size, not the engine's outer
    ``ResourcePlan.batch_size`` — that's an unrelated DataLoader knob).

    effq shape per step: (n_yz, n_yz, n_t_effq) where
        n_yz       = npixpersuper * nimperpix  (pixel axes; good proxy per user)
        n_t_effq   = N_T_STEP_MAX + 2*K_SIGMA*SIGMA_DL_TICKS
                   = 50 + 60 = 110 ticks (DL axis; replaces ntickperslice=32).
    During eval_qeff, intermediate tensors also include prod(npoints) GL points,
    giving peak_effq_B = b0 * n_yz² * n_t_effq * prod(npoints) * 8.

    chunksum_q is the ChunkSum output whose data shape per chunk is
    chunk_shape = (n_yz, n_yz, ntickperslice); N_chunks ≤ b0 so
    chunksum_q_B ≤ b0 * n_yz² * ntickperslice * prod(npoints) * 8.
    """
    nimpsuper = npixpersuper * nimperpix
    b0 = int(batch_scheme[0])
    b1 = int(batch_scheme[1])

    # DL box size: step extent + diffusion on both sides.
    n_t_effq = N_T_STEP_MAX + 2 * K_SIGMA * SIGMA_DL_TICKS  # 50 + 60 = 110

    # Stage 1 — effq (qblock from raster; torch.float64, 8 B).
    # Peak arises inside eval_qeff (raster/steps.py:765-769) at the
    # torch.where(mask, eval_qmodel(qpoint), eval_qmodel(qline)) call.
    # Python eagerly evaluates both branches, so at the torch.where call
    # four tensors of shape (b0, *npoints, *universal_shape) coexist:
    #   [1] torch.zeros output (still referenced by 'charge')
    #   [2] eval_qmodel(qpoint) result
    #   [3] eval_qmodel(qline) result
    #   [4] torch.where output
    # Peak = 4 × base, where base = b0 * prod(npoints) * n_yz^2 * n_t_effq * 8B.
    effq_elems = (nimpsuper ** (VDIM - 1)) * n_t_effq * _prod(npoints) * b0
    effq_B = effq_elems * 8 * 4

    # Stage 2 — chunksum_q (signal block after ChunkSum; torch.float64).
    # ChunkSum collapses qblock into chunks of shape chunk_shape;
    # the time axis shrinks from n_t_effq back to ntickperslice per chunk.
    chunksum_q_elems = (nimpsuper ** (VDIM - 1)) * int(ntickperslice) * _prod(npoints) * b0
    chunksum_q_B = chunksum_q_elems * 8

    # Stage 3 — convo: peak during interlaced FFT (interlaced_symm_v2 in convo.py).
    # zero_pad is applied AFTER de-interlacing (per-lane): tensor = (b1, o_y, o_z, o_t).
    # At the product step `C = fftn(res)*fftn(meas_)`, 4 complex128 buffers coexist:
    #   meas accumulator, zero_pad output (still-alive Python local), fftn output, product.
    # 4 × 16 B/elem = 64 B/elem. Larger b1 → more memory.
    convo_B = b1 * _prod(convo_o_shape) * 64

    # Stage 4 — chunksum_i (post-convo ChunkSum; torch.float32).
    chunksum_i_B = n_active_pixels * _prod(chunksum_i_shape) * 4

    # Stage 5 — chunksum_readout (final readout currents; torch.float32).
    # response_shape is in inter-pixel sample units; divide by nimperpix to get pixels.
    resp_pix = math.ceil(int(response_shape[1]) / nimperpix)
    chunksum_readout_B = (
        (n_active_pixels + int(response_shape[0])) * resp_pix
        * int(twindow_max) * 4
    )

    return {
        "effq": int(effq_B),
        "chunksum_q": int(chunksum_q_B),
        "convo": int(convo_B),
        "chunksum_i": int(chunksum_i_B),
        "chunksum_readout": int(chunksum_readout_B),
    }


# ------------------------------------------------------------ recommendations

def make_recommendations(
    peak_stage: str,
    stage: dict[str, int],
    cfg: dict[str, Any],
    *,
    n_active_pixels: int,
    gpu_bytes: int,
    response_shape: tuple,
) -> list[dict]:
    """Suggest concrete ``apply_suggestion``-compatible edits.

    `field` names are exactly the entries in
    ``skill.yaml -> config.allowed_fields`` so the agent can pipe these
    directly into ``apply_suggestion``.
    """
    budget = int(gpu_bytes * GPU_USABLE_FRACTION)
    peak_B = stage[peak_stage]
    if peak_B <= budget:
        return []

    recs: list[dict] = []
    cur_bs = list(cfg.get("batch_scheme", TRED_BATCH_SCHEME))
    b0, b1 = int(cur_bs[0]), int(cur_bs[1])

    if peak_stage in ("effq", "chunksum_q"):
        # effq scales linearly with batch_scheme[0]; recommend the largest
        # b0 that fits, with a floor of 1.
        per_b0 = peak_B // max(1, b0)
        new_b0 = max(1, budget // max(1, per_b0))
        if new_b0 < b0:
            recs.append({
                "action": "set",
                "field": "batch_scheme",
                "suggested_value": [int(new_b0), b1],
                "rationale": (
                    f"peak_stage={peak_stage} scales as batch_scheme[0]; "
                    f"reducing it from {b0} to {new_b0} brings stage_bytes from "
                    f"{peak_B/1024**3:.2f} GB to {(per_b0*new_b0)/1024**3:.2f} GB "
                    f"(budget {budget/1024**3:.2f} GB). batch_scheme[1]={b1} unchanged."
                ),
            })
    elif peak_stage == "convo":
        # Peak = b1 × prod(convo_o_shape) × 64 B (per-lane complex128, 4 buffers).
        # Reduce batch_scheme[1] (b1) to stay within budget.
        convo_o_shape = cfg.get("convo_o_shape", TRED_CONVO_O_SHAPE)
        prod_c = _prod(convo_o_shape)
        b1_max = max(1, budget // max(1, prod_c * 64))
        if b1_max < b1:
            recs.append({
                "action": "set",
                "field": "batch_scheme",
                "suggested_value": [b0, int(b1_max)],
                "rationale": (
                    f"peak_stage=convo: peak = b1 × prod(convo_o_shape) × 64 B "
                    f"(complex128, 4 buffers coexist at FFT product step); b1={b1} → "
                    f"{b1 * prod_c * 64 / 1024**3:.2f} GB. "
                    f"Reducing batch_scheme[1] from {b1} to {b1_max} fits within "
                    f"budget {budget/1024**3:.2f} GB. "
                    f"batch_scheme[0]={b0} unchanged."
                ),
            })
    elif peak_stage == "chunksum_i":
        cur = list(cfg.get("chunksum_i_shape", TRED_CHUNKSUM_I_SHAPE))
        if cur[2] % 2 == 0 and (cur[2] // 2) > 0:
            new_shape = [cur[0], cur[1], cur[2] // 2]
            recs.append({
                "action": "set",
                "field": "chunksum_i_shape",
                "suggested_value": new_shape,
                "rationale": (
                    f"peak_stage=chunksum_i scales as N_active * prod(shape); halving "
                    f"chunksum_i_shape[2] from {cur[2]} to {cur[2]//2} halves the "
                    f"product (constraint: must divide convo_o_shape[2] and "
                    f"chunk_shape[2]=ntickperslice; verify with validate_shapes.py)."
                ),
            })
    elif peak_stage == "chunksum_readout":
        # twindow_max is NOT a memory knob — it must cover the physics time
        # window or signals get cut off. None of the allowed_fields reduces
        # this stage; surface that and tell the agent to escalate.
        recs.append({
            "action": "advisory",
            "field": "chunksum_readout",
            "suggested_value": None,
            "rationale": (
                f"peak_stage=chunksum_readout = (N_active + response[0]) * "
                f"ceil(response[1]/nimperpix) * twindow_max * 4 = {peak_B/1024**3:.2f} GB > "
                f"budget {budget/1024**3:.2f} GB. N_active={n_active_pixels:,} "
                f"is the peak unique-pixel count over (TPC, outer-batch) "
                f"tuples. twindow_max must cover the physics time window, "
                f"and the other allowed_fields do not appear in the "
                f"chunksum_readout formula. Escalate: use a larger GPU or "
                f"split the event upstream before passing it to TRED."
            ),
        })
    return recs


def build_suggested_config(
    args,
    cfg: dict[str, Any],
    summary_recs: list[dict],
) -> dict[str, Any]:
    """Combine user-provided paths with memory-driven recommendations.

    The skill renders any key the user puts in their base config; this
    block is what the agent / user would copy into base.yaml (or feed
    into ``apply_suggestion``). We never include keys the user didn't
    pass and we didn't recommend — TRED's own defaults apply for
    everything else.
    """
    suggested: dict[str, Any] = {}

    # Carry forward whatever the rendered config already has — pass-throughs.
    for k in ("module_yaml", "tile_yaml", "response_path",
              "batch_scheme", "convo_o_shape", "chunksum_i_shape",
              "chunksum_readout_shape", "twindow_max", "npixpersuper",
              "ntickperslice"):
        if k in cfg:
            suggested[k] = cfg[k]

    # Overlay user-given paths from the CLI (these may not be in `cfg`
    # if the user invoked the helper without a rendered config).
    if args.module_yaml is not None:
        suggested["module_yaml"] = str(args.module_yaml)
    if args.tile_yaml is not None:
        suggested["tile_yaml"] = str(args.tile_yaml)
    if args.response is not None:
        suggested["response_path"] = str(args.response)

    # Apply memory-driven recommendations on top. Last-write-wins for
    # the same field; rationale stays in the per-event recs above.
    for rec in summary_recs:
        if rec["action"] in ("set", "scale") and rec["suggested_value"] is not None:
            suggested[rec["field"]] = rec["suggested_value"]
    return suggested


# --------------------------------------------------------- segments parsing

def load_segments(path: Path, event_id: str | None) -> tuple[dict[str, dict], list[str]]:
    """Read the segments dataset; group by event_id.

    Returns (events, warnings):
      events: dict mapping str(event_id) to a column-dict of numpy arrays
              for STEP_FLOAT_FIELDS plus n_segments.
      warnings: list of strings flagging schema oddities.
    """
    warnings: list[str] = []
    with h5py.File(path, "r") as f:
        if SEGMENTS_DATASET not in f or not isinstance(f[SEGMENTS_DATASET], h5py.Dataset):
            raise ValueError(
                f"{path} has no top-level '{SEGMENTS_DATASET}' dataset; "
                "this estimator only supports the NDLAr steps schema.")
        seg = f[SEGMENTS_DATASET]
        names = seg.dtype.names or ()
        for fld in (EVENT_ID_FIELD,) + STEP_FLOAT_FIELDS:
            if fld not in names:
                raise ValueError(
                    f"'{SEGMENTS_DATASET}' lacks field '{fld}'; available: {names}")
        ev_ids = seg[EVENT_ID_FIELD][:]
        # Bulk-read once; numpy slicing per event is cheap.
        cols = {fld: seg[fld][:] for fld in STEP_FLOAT_FIELDS}

    if event_id is not None:
        try:
            target = type(ev_ids[0])(int(event_id))   # match dtype
        except Exception:
            target = ev_ids[0]
        mask_global = ev_ids == target
        if not np.any(mask_global):
            warnings.append(f"--event-id {event_id} not found in {path}")
            return {}, warnings
        unique = [target]
        idx_for = {str(int(target)): np.nonzero(mask_global)[0]}
    else:
        unique, inverse = np.unique(ev_ids, return_inverse=True)
        idx_for = {str(int(eid)): np.nonzero(inverse == i)[0]
                   for i, eid in enumerate(unique)}

    events: dict[str, dict] = {}
    for eid_str, idxs in idx_for.items():
        events[eid_str] = {
            "n_segments": int(idxs.size),
            **{fld: cols[fld][idxs] for fld in STEP_FLOAT_FIELDS},
        }
    return events, warnings


# ------------------------------------------------------------ main

def load_config(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    return yaml.safe_load(path.read_text()) or {}


def load_response(path: Path | None) -> tuple[bool, int | None, tuple[int, int, int]]:
    """Return (present, nimperpix, response_shape)."""
    if path is None or not path.exists():
        return False, None, (TRED_NIMPERPIX * 9, TRED_NIMPERPIX * 9, 6400)
    with np.load(path) as fres:
        nimperpix = int(fres["npath"])
        rshape = tuple(int(x) for x in fres["response"].shape)
    return True, nimperpix, rshape


def coerce_tuple(v, default):
    if v is None:
        return tuple(default)
    if isinstance(v, (list, tuple)):
        return tuple(int(x) for x in v)
    raise ValueError(f"expected list/tuple, got {type(v).__name__}: {v!r}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--in", dest="in_path", required=True, type=Path,
                   help="NDLAr 'steps' HDF5 input")
    p.add_argument("--out", dest="out_path", required=True, type=Path,
                   help="output JSON report")
    p.add_argument("--module-yaml", required=True, type=Path,
                   help="detector module YAML (drift_length, tpc_offsets, ...)")
    p.add_argument("--tile-yaml", required=True, type=Path,
                   help="tile layout YAML (pixel_pitch, tile_positions, ...)")
    p.add_argument("--config", type=Path, default=None,
                   help="rendered config YAML; defaults from upstream module-level globals if omitted")
    p.add_argument("--response", type=Path, default=None,
                   help="response NPZ; if absent, fall back to (nimperpix*9, nimperpix*9, 6400)")
    p.add_argument("--gpu-bytes", type=int, default=None,
                   help="per-GPU available bytes (recommendations only emitted when set)")
    p.add_argument("--event-id", type=str, default=None,
                   help="restrict report to a single event")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    npoints = coerce_tuple(cfg.get("npoints"), TRED_NPOINTS)
    npixpersuper = int(cfg.get("npixpersuper", TRED_NPIXPERSUPER))
    convo_o_shape = coerce_tuple(cfg.get("convo_o_shape"), TRED_CONVO_O_SHAPE)
    chunksum_i_shape = coerce_tuple(cfg.get("chunksum_i_shape"), TRED_CHUNKSUM_I_SHAPE)
    chunksum_readout_shape = coerce_tuple(
        cfg.get("chunksum_readout_shape"), TRED_CHUNKSUM_READOUT_SHAPE)
    twindow_max = int(cfg.get("twindow_max", TRED_TWINDOW_MAX))
    batch_scheme = coerce_tuple(cfg.get("batch_scheme"), TRED_BATCH_SCHEME)
    batch_scheme_from_user = "batch_scheme" in cfg

    response_present, response_nimperpix, response_shape = load_response(args.response)
    nimperpix = response_nimperpix if response_present else TRED_NIMPERPIX

    warnings: list[str] = []
    if not response_present:
        warnings.append(
            f"response NPZ not provided or missing; assuming response_shape="
            f"{tuple(response_shape)} and nimperpix={nimperpix}.")

    borders, pitch = parse_tpc_borders(args.module_yaml, args.tile_yaml)
    events_in, segs_warnings = load_segments(args.in_path, args.event_id)
    warnings.extend(segs_warnings)

    event_reports: list[dict] = []
    by_stage_max: dict[str, int] = {k: 0 for k in
                                    ("effq", "chunksum_q", "convo", "chunksum_i",
                                     "chunksum_readout")}
    max_peak_bytes = 0
    max_peak_event_id: str | None = None
    n_overrun = 0

    summary_recs: list[dict] = []
    for eid, rows in sorted(events_in.items(), key=lambda kv: int(kv[0])):
        n_active, n_tpcs_hit = per_event_active_pixels(rows, borders, pitch)
        sb = stage_bytes(
            n_active_pixels=n_active,
            nimperpix=nimperpix,
            npixpersuper=npixpersuper,
            npoints=npoints,
            convo_o_shape=convo_o_shape,
            chunksum_i_shape=chunksum_i_shape,
            chunksum_readout_shape=chunksum_readout_shape,
            twindow_max=twindow_max,
            batch_scheme=batch_scheme,
            response_shape=response_shape,
        )
        peak_stage = max(sb, key=sb.get)
        peak_B = sb[peak_stage]
        for k, v in sb.items():
            if v > by_stage_max[k]:
                by_stage_max[k] = v
        if peak_B > max_peak_bytes:
            max_peak_bytes = peak_B
            max_peak_event_id = eid

        fits = True
        recs: list[dict] = []
        if args.gpu_bytes is not None:
            fits = peak_B <= int(args.gpu_bytes * GPU_USABLE_FRACTION)
            if not fits:
                n_overrun += 1
                recs = make_recommendations(
                    peak_stage, sb,
                    {
                        "convo_o_shape": convo_o_shape,
                        "chunksum_i_shape": chunksum_i_shape,
                        "chunksum_readout_shape": chunksum_readout_shape,
                        "twindow_max": twindow_max,
                        "batch_scheme": batch_scheme,
                    },
                    n_active_pixels=n_active,
                    gpu_bytes=args.gpu_bytes,
                    response_shape=response_shape,
                )
                summary_recs.extend(recs)

        event_reports.append({
            "event_id": eid,
            "n_segments": rows["n_segments"],
            "n_active_pixels": int(n_active),
            "n_tpcs_hit": int(n_tpcs_hit),
            "stage_bytes": sb,
            "peak_bytes": int(peak_B),
            "peak_stage": peak_stage,
            "fits_in_gpu": bool(fits),
            "recommendations": recs,
        })

    # Suggested config: user-provided keys + memory-driven recommendations.
    # Pass the resolved cfg so existing values (from --config) flow through.
    cfg_for_suggest = dict(cfg)
    if "batch_scheme" not in cfg_for_suggest:
        # Surface the upstream default verbatim so the user knows what
        # value the estimator used; they can override or accept.
        cfg_for_suggest["batch_scheme"] = list(TRED_BATCH_SCHEME)
    suggested_config = build_suggested_config(args, cfg_for_suggest, summary_recs)

    payload = {
        "input_path": str(args.in_path),
        "config_path": str(args.config) if args.config else None,
        "events": event_reports,
        "summary": {
            "max_peak_bytes": int(max_peak_bytes),
            "max_peak_event_id": max_peak_event_id,
            "by_stage_max": by_stage_max,
            "any_event_overruns_gpu": bool(n_overrun > 0),
            "n_events_overrun": int(n_overrun),
        },
        "assumptions": {
            "batch_scheme": list(batch_scheme),
            "batch_scheme_from_user": bool(batch_scheme_from_user),
            "batch_scheme_upstream_default": list(TRED_BATCH_SCHEME),
            "nimperpix": int(nimperpix),
            "npixpersuper": int(npixpersuper),
            "npoints": list(npoints),
            "k": K_SIGMA,
            "vdim": VDIM,
            "sigma_dl_ticks": SIGMA_DL_TICKS,
            "n_t_step_max": N_T_STEP_MAX,
            "n_t_effq": N_T_STEP_MAX + 2 * K_SIGMA * SIGMA_DL_TICKS,
            "response_present": bool(response_present),
            "response_shape": list(response_shape),
            "module_yaml": str(args.module_yaml),
            "tile_yaml": str(args.tile_yaml),
            "gpu_bytes": int(args.gpu_bytes) if args.gpu_bytes is not None else None,
            "n_active_pixels_method": "per_tpc_voxel_set",
            "pitch_cm": float(pitch),
            "n_tpcs": int(borders.shape[0]),
        },
        "suggested_config": suggested_config,
        "warnings": warnings,
    }

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
