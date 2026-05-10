"""Tests for skills/tred/scripts/recommend_config.py.

The recommender is the LLM-facing tool that composes a complete
config.yaml. These tests pin its key invariants so a future "Haiku
strikes again" doesn't silently regress them:

  - Noise CLI in electrons → YAML in ke⁻ (divide by 1000).
  - Field names match TRED's `config.get(...)` keys exactly
    (`uncorr_noise`, `thres_noise`, `reset_noise`).
  - convo_o_shape ≥ per-lane linear-convo target AND 5-smooth.
    (The old `convo_o_shape % lacing == 0` constraint was removed
    upstream and is no longer enforced.)
  - chunksum_i_shape divides chunk_shape and convo_o_shape.
  - .npy response is rejected with a clear message.
  - Generated YAML validates with validate_shapes.py.
  - User overrides win over derived shapes.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / "skills" / "tred" / "scripts" / "recommend_config.py"
VALIDATE = REPO_ROOT / "skills" / "tred" / "scripts" / "validate_shapes.py"
PLAYGROUND = REPO_ROOT / "workspaces" / "packages" / "tred" / "tests" / "playground"
ND_GEOM = REPO_ROOT / "workspaces" / "packages" / "tred" / "tests" / "nd_geometry"

# 2x2 geometry — small enough that segments fall inside the borders.
MODULE_YAML_2x2 = PLAYGROUND / "2x2_mod2mod_variation.yaml"
TILE_YAML_2x2 = PLAYGROUND / "multi_tile_layout-2.4.16.yaml"

# ND-LAr complex (used only when present; not all repos ship it).
MODULE_YAML_ND = ND_GEOM / "ndlar-module.yaml"
TILE_YAML_ND = ND_GEOM / "multi_tile_layout-3.0.40.yaml"


SEG_DTYPE = np.dtype([
    ("event_id", "<u4"),
    ("vertex_id", "<i8"),
    ("segment_id", "<i4"), ("traj_id", "<i4"), ("file_traj_id", "<i4"),
    ("pdg_id", "<i4"), ("pixel_plane", "<i4"),
    ("x_start", "<f4"), ("y_start", "<f4"), ("z_start", "<f4"),
    ("x_end", "<f4"),   ("y_end", "<f4"),   ("z_end", "<f4"),
    ("dE", "<f4"), ("dEdx", "<f4"),
    ("t", "<f4"), ("t_start", "<f4"), ("t_end", "<f4"),
    ("t0", "<f8"), ("t0_start", "<f8"), ("t0_end", "<f8"),
    ("dx", "<f4"), ("long_diff", "<f4"), ("tran_diff", "<f4"),
    ("n_electrons", "<f4"), ("n_photons", "<f4"),
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
])


def _make_synth_segments(path: Path, n: int = 200,
                         y_range_cm: float = 5.0,
                         z_range_cm: float = 5.0) -> Path:
    """Cluster n segments inside 2x2 TPC 0
    (x∈[3.07,33.34], y∈[-62.08,62.08], z∈[2.46,64.54])."""
    rng = np.random.default_rng(42)
    rows = np.zeros(n, dtype=SEG_DTYPE)
    rows["event_id"] = 7
    yc = rng.uniform(-y_range_cm / 2, y_range_cm / 2, n)
    zc = rng.uniform(33.5 - z_range_cm / 2, 33.5 + z_range_cm / 2, n)
    xc = rng.uniform(8.0, 28.0, n)
    step = 0.05
    rows["x_start"] = xc; rows["x_end"] = xc + step
    rows["y_start"] = yc; rows["y_end"] = yc + step
    rows["z_start"] = zc; rows["z_end"] = zc + step
    rows["dE"] = 0.05; rows["dEdx"] = 1.0; rows["dx"] = step * np.sqrt(3)
    with h5py.File(path, "w") as f:
        f.create_dataset("segments", data=rows)
    return path


def _make_response_npz(path: Path, *, npath: int = 10,
                       raw_shape: tuple = (45, 45, 1400)) -> Path:
    arr = np.zeros(raw_shape, dtype=np.float64)
    np.savez(path,
             response=arr,
             npath=np.array(npath, dtype=np.int32),
             time_tick=np.array(0.05, dtype=np.float64),
             drift_length=np.array(10.431, dtype=np.float64),
             bin_size=np.array(0.04434, dtype=np.float64))
    return path


@pytest.fixture
def synth_inputs(tmp_path: Path):
    inp = _make_synth_segments(tmp_path / "input.hdf5")
    resp = _make_response_npz(tmp_path / "response.npz")
    return inp, resp


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, check=True, capture_output=True, text=True)


def _parse_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


# ---------------------------------------------------------- noise units

def test_noise_cli_in_electrons_yaml_in_ke(synth_inputs, tmp_path: Path):
    inp, resp = synth_inputs
    out = tmp_path / "config.yaml"
    _run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(resp),
        "--uncorr-noise", "500",   # electrons
        "--thres-noise", "650",
        "--reset-noise", "900",
        "--output", str(out),
    ])
    cfg = _parse_yaml(out)
    # 500 e- = 0.5 ke-
    assert cfg["uncorr_noise"] == pytest.approx(0.5)
    assert cfg["thres_noise"] == pytest.approx(0.65)
    assert cfg["reset_noise"] == pytest.approx(0.9)


def test_noise_field_names_match_tred(synth_inputs, tmp_path: Path):
    """Reject the haiku-style misnamed keys."""
    inp, resp = synth_inputs
    out = tmp_path / "config.yaml"
    _run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(resp),
        "--uncorr-noise", "500",
        "--thres-noise", "650",
        "--reset-noise", "900",
        "--output", str(out),
    ])
    cfg = _parse_yaml(out)
    # Only the names TRED's graph_effq.fullsim reads.
    for k in ("uncorr_noise", "thres_noise", "reset_noise"):
        assert k in cfg, f"missing required field {k!r}"
    for k in ("uncorrelated_noise", "discriminator_noise"):
        assert k not in cfg, f"misnamed field {k!r} leaked into YAML"


# ---------------------------------------------------------- shape derivation

def test_convo_o_shape_meets_interlaced_convo_bound(synth_inputs, tmp_path: Path):
    """convo_o_shape is the per-lane FFT size (NOT lacing × per-lane).
    Minimum for linear convolution per axis (`tred.convo.dft_shape`):
      per_lane_min[i] = chunk[i]//lacing[i] + response[i]//lacing[i] - 1
    convo_o_shape[i] is rounded up to the cuFFT-cost-optimal 5-smooth
    integer (no lacing-divisibility constraint — that was removed
    upstream).  For nimperpix=10, npixpersuper=4, response raw (45,45,1400) →
    effective (90,90,1400):
      spatial: per_lane_min=12, cost_optimal_smooth(12) = 12 (=2²·3)
      time   : per_lane_min=1431, cost_optimal_smooth(1431) = 1536 (=2^9·3)"""
    inp, resp = synth_inputs
    out = tmp_path / "config.yaml"
    _run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(resp),
        "--output", str(out),
    ])
    cfg = _parse_yaml(out)
    nimperpix = 10  # synth response sets npath=10
    chunk = (cfg["npixpersuper"] * nimperpix, cfg["npixpersuper"] * nimperpix, cfg["ntickperslice"])
    eff = (90, 90, 1400)
    lacing = (nimperpix, nimperpix, 1)
    convo = cfg["convo_o_shape"]
    for i in range(3):
        per_lane_min = chunk[i] // lacing[i] + eff[i] // lacing[i] - 1
        # convo_o_shape IS the per-lane FFT size — compare directly, not divided by lacing
        assert convo[i] >= per_lane_min, (
            f"convo_o_shape[{i}]={convo[i]} < per-lane "
            f"linear-convo bound {per_lane_min}"
        )
    # cost_optimal_smooth(12) = 12 (=2²·3, cost=13.2 < 16 for pure 2^4);
    # cost_optimal_smooth(1431) = 1536 (=2^9·3).
    assert convo == [12, 12, 1536]


def test_convo_o_shape_satisfies_smoothness_rule(synth_inputs, tmp_path: Path):
    """Each axis must be 2^N · 3^M · 5^L · 7^K with M, L, K ∈ {0, 1}."""
    inp, resp = synth_inputs
    out = tmp_path / "config.yaml"
    _run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(resp),
        "--output", str(out),
    ])
    cfg = _parse_yaml(out)
    for n in cfg["convo_o_shape"]:
        m = int(n)
        # Strip 2s freely.
        while m % 2 == 0:
            m //= 2
        # Now m is odd. Must be a divisor of 3·5·7 = 105 (i.e.
        # M+L+K each ≤ 1). Valid odd parts: 1, 3, 5, 7, 15, 21, 35, 105.
        assert m in {1, 3, 5, 7, 15, 21, 35, 105}, (
            f"convo_o_shape entry {n} odd-part={m} violates rule "
            f"(2^N · 3^M · 5^L · 7^K with M,L,K ∈ {{0,1}})"
        )


def test_chunksum_i_shape_divides_chunk_and_convo(synth_inputs, tmp_path: Path):
    inp, resp = synth_inputs
    out = tmp_path / "config.yaml"
    _run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(resp),
        "--output", str(out),
    ])
    cfg = _parse_yaml(out)
    chunk = (cfg["npixpersuper"] * 10, cfg["npixpersuper"] * 10, cfg["ntickperslice"])
    convo = cfg["convo_o_shape"]
    csum_i = cfg["chunksum_i_shape"]
    for i in range(3):
        assert chunk[i] % csum_i[i] == 0, (
            f"chunksum_i_shape[{i}]={csum_i[i]} does not divide chunk_shape[{i}]={chunk[i]}"
        )
        assert convo[i] % csum_i[i] == 0, (
            f"chunksum_i_shape[{i}]={csum_i[i]} does not divide convo_o_shape[{i}]={convo[i]}"
        )


def test_output_validates_with_validate_shapes(synth_inputs, tmp_path: Path):
    inp, resp = synth_inputs
    out = tmp_path / "config.yaml"
    _run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(resp),
        "--output", str(out),
    ])
    # validate_shapes uses nimperpix=10 by default; we set npath=10 in the
    # synthetic response so they agree.
    res = subprocess.run(
        [sys.executable, str(VALIDATE), "--config", str(out), "--nimperpix", "10"],
        capture_output=True, text=True,
    )
    assert res.returncode == 0, (
        f"validate_shapes failed: stdout={res.stdout!r} stderr={res.stderr!r}"
    )


# ---------------------------------------------------------- response file

def test_npy_response_rejected(synth_inputs, tmp_path: Path):
    inp, _ = synth_inputs
    npy = tmp_path / "response.npy"
    np.save(npy, np.zeros((45, 45, 1400)))
    out = tmp_path / "config.yaml"
    res = subprocess.run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(npy),
        "--output", str(out),
    ], capture_output=True, text=True)
    assert res.returncode != 0
    msg = (res.stderr + res.stdout).lower()
    assert ".npz" in msg, "error must point at .npz requirement"
    assert "npath" in msg, "error must list required keys"


def test_response_npz_missing_keys_rejected(synth_inputs, tmp_path: Path):
    inp, _ = synth_inputs
    bad = tmp_path / "bad.npz"
    np.savez(bad, response=np.zeros((45, 45, 1400)))   # missing npath etc
    out = tmp_path / "config.yaml"
    res = subprocess.run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(bad),
        "--output", str(out),
    ], capture_output=True, text=True)
    assert res.returncode != 0
    assert "missing keys" in (res.stderr + res.stdout).lower()


# ---------------------------------------------------------- batch_scheme tuning

def test_batch_scheme_tuned_to_budget(tmp_path: Path):
    """A larger fixture so N_active is big enough that the convo stage
    actually exceeds a 200 MB budget at the default batch_scheme."""
    inp = _make_synth_segments(tmp_path / "input.hdf5", n=4000,
                               y_range_cm=30.0, z_range_cm=40.0)
    resp = _make_response_npz(tmp_path / "response.npz")
    out = tmp_path / "config.yaml"
    rep = tmp_path / "report.json"
    # Tight budget — 200 MB — forces convo tuning: convo peak = b1 × prod(convo_o_shape) × 64 B
    # (4× complex128 buffers at the FFT product step). At default b1=50 and
    # convo_o_shape=[12,12,1536]: 50×12×12×1536×64 ≈ 0.66 GB ≫ 0.17 GB.
    _run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(resp),
        "--gpu-bytes", str(200 * 1024**2),
        "--output", str(out),
        "--report", str(rep),
    ])
    cfg = _parse_yaml(out)
    # batch_scheme[0] must drop or batch_scheme[1] must rise from defaults
    # (100, 50) once budget bites.
    bs = cfg["batch_scheme"]
    assert bs != [100, 50], (
        f"batch_scheme should have been tuned away from [100,50]; got {bs}"
    )

    report = json.loads(rep.read_text())
    assert "stage_bytes_at_peak" in report
    # convo specifically is tunable; it must fit (or advisory is on
    # something else).
    budget = int(200 * 1024**2 * 0.85)
    if report["advisory"] is None:
        for k, v in report["stage_bytes_at_peak"].items():
            assert v <= budget, f"stage {k}={v} > budget {budget} but no advisory"


# ---------------------------------------------------------- user overrides

def test_user_override_wins_over_derived_shape(synth_inputs, tmp_path: Path):
    inp, resp = synth_inputs
    user_yaml = tmp_path / "user.yaml"
    # 200 = 2^3·5²·5 (5-smooth, divisible by 10). 1600 = 2^6·5² (5-smooth,
    # divisible by 32 so chunksum_i_shape[2]=32 still divides it).
    user_yaml.write_text("convo_o_shape: [200, 200, 1600]\n")
    out = tmp_path / "config.yaml"
    _run([
        sys.executable, str(HELPER),
        "--in", str(inp), "--out", str(out),
        "--module-yaml", str(MODULE_YAML_2x2),
        "--tile-yaml", str(TILE_YAML_2x2),
        "--response", str(resp),
        "--config", str(user_yaml),
        "--output", str(out),
    ])
    cfg = _parse_yaml(out)
    # User's convo_o_shape wins...
    assert cfg["convo_o_shape"] == [200, 200, 1600]
    # ...and chunksum_i_shape is re-derived from gcd(chunk, user_convo_o)
    # so the constraint still holds.
    chunk = (cfg["npixpersuper"] * 10, cfg["npixpersuper"] * 10, cfg["ntickperslice"])
    csum_i = cfg["chunksum_i_shape"]
    for i in range(3):
        assert chunk[i] % csum_i[i] == 0
        assert cfg["convo_o_shape"][i] % csum_i[i] == 0
