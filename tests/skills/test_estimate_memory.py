"""Smoke + invariant tests for skills/tred/scripts/estimate_memory.py.

The helper is fully torch-free, so these tests run offline. We
synthesise a tiny NDLAr-style HDF5 inside one of the playground 2x2
TPCs, invoke the helper, and verify both the per-event invariants and
the recommendations engine.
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


REPO_ROOT = Path(__file__).resolve().parents[2]
HELPER = REPO_ROOT / "skills" / "tred" / "scripts" / "estimate_memory.py"
PLAYGROUND = REPO_ROOT / "workspaces" / "packages" / "tred" / "tests" / "playground"
MODULE_YAML = PLAYGROUND / "2x2_mod2mod_variation.yaml"
TILE_YAML = PLAYGROUND / "multi_tile_layout-2.4.16.yaml"


# Hand-computed defaults — must match the upstream literals in
# estimate_memory.py (TRED_*).
# nimpsuper = npixpersuper * nimperpix = 4 * 10 = 40
# chunk_shape = (40, 40, 32); prod = 51_200
# npoints = (2, 2, 2)
# effq lower bound: prod(chunk_shape) * batch_scheme[0] * prod(npoints) * 8 (float64)
EFFQ_ELEMS_PER_B0 = 40 ** 2 * 32 * 8                          # 409_600
EFFQ_BYTES_PER_B0 = EFFQ_ELEMS_PER_B0 * 8                     # float64 = 3_276_800 B per batch_scheme[0]
TRED_DEFAULT_BATCH_SCHEME = (100, 50)                         # graph_effq.py:718

# convo: b1 * prod(4,4,2048) * 64  (complex128 = 16 B; 4 buffers coexist at FFT product
# step: meas accum, zero_pad output, fftn output, product; zero_pad is per-lane after
# de-interlacing; o_shape IS the per-lane FFT size).
CONVO_PROD = 4 * 4 * 2048
CHUNKSUM_I_PROD = 4 * 4 * 32

# response defaults when no NPZ provided.
RESPONSE_FALLBACK_SHAPE = (90, 90, 6400)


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


def _mk_event(eid: int, n: int, y_range_cm: float, z_range_cm: float,
              rng: np.random.Generator) -> np.ndarray:
    """Generate n segments concentrated inside 2x2 TPC 0 (x∈[3.07, 33.34],
    y∈[-62.08, 62.08], z∈[2.46, 64.54])."""
    rows = np.zeros(n, dtype=SEG_DTYPE)
    rows["event_id"] = eid
    yc = rng.uniform(-y_range_cm / 2, y_range_cm / 2, n)
    zc = rng.uniform(33.5 - z_range_cm / 2, 33.5 + z_range_cm / 2, n)
    xc = rng.uniform(8.0, 28.0, n)
    step = 0.05
    rows["x_start"] = xc; rows["x_end"] = xc + step
    rows["y_start"] = yc; rows["y_end"] = yc + step
    rows["z_start"] = zc; rows["z_end"] = zc + step
    rows["dE"] = 0.05
    rows["dEdx"] = 1.0
    rows["dx"] = step * np.sqrt(3)
    return rows


@pytest.fixture
def synth_segments_hdf5(tmp_path: Path) -> Path:
    rng = np.random.default_rng(42)
    eventA = _mk_event(101, 200, y_range_cm=5.0, z_range_cm=5.0, rng=rng)
    eventB = _mk_event(202, 5000, y_range_cm=30.0, z_range_cm=40.0, rng=rng)
    segments = np.concatenate([eventA, eventB])
    path = tmp_path / "synth_2x2.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("segments", data=segments)
    return path


def _run(args: list[str]) -> dict:
    out = subprocess.run(args, check=True, capture_output=True, text=True)
    return out


def _read_report(out_path: Path) -> dict:
    return json.loads(out_path.read_text())


def test_helper_runs_and_returns_stable_shape(synth_segments_hdf5, tmp_path):
    out = tmp_path / "report.json"
    _run([
        sys.executable, str(HELPER),
        "--in", str(synth_segments_hdf5), "--out", str(out),
        "--module-yaml", str(MODULE_YAML), "--tile-yaml", str(TILE_YAML),
    ])
    report = _read_report(out)
    assert {e["event_id"] for e in report["events"]} == {"101", "202"}
    expected_keys = {"effq", "chunksum_q", "convo", "chunksum_i", "chunksum_readout"}
    for ev in report["events"]:
        assert set(ev["stage_bytes"]) == expected_keys
        assert ev["peak_stage"] in expected_keys
        assert ev["peak_bytes"] == max(ev["stage_bytes"].values())
    assert report["assumptions"]["nimperpix"] == 10
    assert report["assumptions"]["response_present"] is False
    assert report["assumptions"]["n_active_pixels_method"] == "per_tpc_voxel_set"
    assert report["assumptions"]["batch_scheme"] == list(TRED_DEFAULT_BATCH_SCHEME)
    assert report["assumptions"]["batch_scheme_from_user"] is False
    # suggested_config carries the user-given paths even with no overrun.
    assert "suggested_config" in report
    assert report["suggested_config"]["module_yaml"] == str(MODULE_YAML)
    assert report["suggested_config"]["tile_yaml"] == str(TILE_YAML)


def test_active_pixel_voxel_set_bounded_by_bb(synth_segments_hdf5, tmp_path):
    """Voxel-set count must be ≤ bounding-box upper bound and > 0."""
    out = tmp_path / "report.json"
    _run([
        sys.executable, str(HELPER),
        "--in", str(synth_segments_hdf5), "--out", str(out),
        "--module-yaml", str(MODULE_YAML), "--tile-yaml", str(TILE_YAML),
    ])
    report = _read_report(out)
    pitch_cm = report["assumptions"]["pitch_cm"]
    by_id = {e["event_id"]: e for e in report["events"]}

    assert report["assumptions"]["n_active_pixels_method"] == "per_tpc_voxel_set"

    # Event 101: 200 endpoints in 5cm × 5cm region. BB upper bound:
    # ⌈5/pitch⌉+1 cells per side → 13×13 = 169 at pitch 0.4434.
    bb_upper = (math.ceil(5.0 / pitch_cm) + 1) ** 2
    n101 = by_id["101"]["n_active_pixels"]
    assert 0 < n101 <= bb_upper, f"event 101 voxel set {n101} not in (0, {bb_upper}]"
    assert by_id["101"]["n_tpcs_hit"] == 1

    # Event 202: 5000 endpoints in 30 × 40 cm region.
    n_y = math.ceil(30.0 / pitch_cm) + 1
    n_z = math.ceil(40.0 / pitch_cm) + 1
    bb_upper_202 = n_y * n_z
    n202 = by_id["202"]["n_active_pixels"]
    assert 0 < n202 <= bb_upper_202


def test_voxel_set_dedupes_concentrated_endpoints(tmp_path):
    """Co-located segments should collapse to a few unique pixel cells."""
    rng = np.random.default_rng(0)
    n = 1000
    rows = np.zeros(n, dtype=SEG_DTYPE)
    rows["event_id"] = 999
    # All segments cluster in a 0.5 cm × 0.5 cm region — so at pitch
    # 0.4434 cm there should be only 1-2 unique pixel cells per axis.
    rows["y_start"] = rng.uniform(0.0, 0.5, n)
    rows["z_start"] = rng.uniform(33.5, 34.0, n)
    rows["x_start"] = rng.uniform(8.0, 28.0, n)
    rows["y_end"] = rows["y_start"] + 0.01
    rows["z_end"] = rows["z_start"] + 0.01
    rows["x_end"] = rows["x_start"] + 0.01
    rows["dE"] = 0.05
    rows["dEdx"] = 1.0
    rows["dx"] = 0.01

    path = tmp_path / "tight.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("segments", data=rows)

    out = tmp_path / "tight_report.json"
    _run([
        sys.executable, str(HELPER),
        "--in", str(path), "--out", str(out),
        "--module-yaml", str(MODULE_YAML), "--tile-yaml", str(TILE_YAML),
    ])
    report = _read_report(out)
    n_active = report["events"][0]["n_active_pixels"]
    # 0.5 cm at 0.4434 pitch = 1-2 cells per axis, so 1-4 unique cells total.
    assert 1 <= n_active <= 9, (
        f"clustered endpoints should dedupe to <10 cells, got {n_active}"
    )


def test_stage_byte_formulas_at_default_config(synth_segments_hdf5, tmp_path):
    out = tmp_path / "report.json"
    _run([
        sys.executable, str(HELPER),
        "--in", str(synth_segments_hdf5), "--out", str(out),
        "--module-yaml", str(MODULE_YAML), "--tile-yaml", str(TILE_YAML),
    ])
    report = _read_report(out)
    by_id = {e["event_id"]: e for e in report["events"]}
    ev = by_id["202"]
    n_active = ev["n_active_pixels"]
    b0, b1 = TRED_DEFAULT_BATCH_SCHEME

    # effq formula uses batch_scheme[0], not the engine outer batch.
    assert ev["stage_bytes"]["effq"] == EFFQ_BYTES_PER_B0 * b0
    assert ev["stage_bytes"]["chunksum_q"] == ev["stage_bytes"]["effq"]

    # convo: b1 × prod(convo_o_shape) × 64 B (complex128, 4 buffers; per-lane after de-interlace)
    assert ev["stage_bytes"]["convo"] == b1 * CONVO_PROD * 64

    # chunksum_i: n_active * prod(4,4,32) * 4
    assert ev["stage_bytes"]["chunksum_i"] == n_active * CHUNKSUM_I_PROD * 4

    # chunksum_readout: (n_active + 90) * 90 * 7200 * 4 (response fallback)
    expected_readout = (n_active + RESPONSE_FALLBACK_SHAPE[0]) \
                       * RESPONSE_FALLBACK_SHAPE[1] * 7200 * 4
    assert ev["stage_bytes"]["chunksum_readout"] == expected_readout


def test_user_batch_scheme_propagates(synth_segments_hdf5, tmp_path):
    """User's batch_scheme in --config must drive the formula and
    flow through to suggested_config."""
    cfg = tmp_path / "user.yaml"
    cfg.write_text("batch_scheme: [40, 80]\n")
    out = tmp_path / "report.json"
    _run([
        sys.executable, str(HELPER),
        "--in", str(synth_segments_hdf5), "--out", str(out),
        "--module-yaml", str(MODULE_YAML), "--tile-yaml", str(TILE_YAML),
        "--config", str(cfg),
    ])
    report = _read_report(out)
    assert report["assumptions"]["batch_scheme"] == [40, 80]
    assert report["assumptions"]["batch_scheme_from_user"] is True
    # effq scales with batch_scheme[0] = 40, not the upstream 100.
    ev = next(e for e in report["events"] if e["event_id"] == "202")
    assert ev["stage_bytes"]["effq"] == EFFQ_BYTES_PER_B0 * 40
    assert report["suggested_config"]["batch_scheme"] == [40, 80]


def test_recommendations_emitted_when_overrun(synth_segments_hdf5, tmp_path):
    out = tmp_path / "report.json"
    _run([
        sys.executable, str(HELPER),
        "--in", str(synth_segments_hdf5), "--out", str(out),
        "--module-yaml", str(MODULE_YAML), "--tile-yaml", str(TILE_YAML),
        "--gpu-bytes", "1073741824",   # 1 GB — small enough to overrun event 202
    ])
    report = _read_report(out)
    assert report["summary"]["any_event_overruns_gpu"] is True
    assert report["summary"]["n_events_overrun"] >= 1
    overrun = [e for e in report["events"] if not e["fits_in_gpu"]]
    assert overrun, "expected at least one over-budget event"
    for ev in overrun:
        assert ev["recommendations"], (
            f"event {ev['event_id']} overran but emitted no recommendations"
        )
        for rec in ev["recommendations"]:
            assert rec["action"] in ("set", "scale", "advisory")
            # `advisory` recs use synthetic fields that name the offending
            # stage (e.g. "chunksum_readout"); "set"/"scale" recs target a
            # real allowed_field name.
            assert rec["field"] in {
                "batch_scheme", "convo_o_shape", "chunksum_i_shape",
                "chunksum_readout_shape", "twindow_max",
                "chunksum_readout",
            }
            assert rec["rationale"]
            # Must NEVER propose reducing twindow_max — that would cut off
            # late-arriving signals; twindow_max sizes the physics window.
            if rec["field"] == "twindow_max" and rec["action"] in ("set", "scale"):
                pytest.fail(f"unexpected twindow_max reduction: {rec}")


def test_suggested_config_includes_user_paths_and_recommendations(synth_segments_hdf5, tmp_path):
    out = tmp_path / "report.json"
    _run([
        sys.executable, str(HELPER),
        "--in", str(synth_segments_hdf5), "--out", str(out),
        "--module-yaml", str(MODULE_YAML), "--tile-yaml", str(TILE_YAML),
        "--gpu-bytes", "1073741824",
    ])
    report = _read_report(out)
    sug = report["suggested_config"]
    # User-provided paths flow through.
    assert sug["module_yaml"] == str(MODULE_YAML)
    assert sug["tile_yaml"] == str(TILE_YAML)
    # No defaults the skill made up: only batch_scheme (carried explicitly
    # so the user sees what was used) and any overrides plus paths.
    assert "convo_o_shape" not in sug
    assert "twindow_max" not in sug


def test_event_id_filter_returns_one_event(synth_segments_hdf5, tmp_path):
    out = tmp_path / "report.json"
    _run([
        sys.executable, str(HELPER),
        "--in", str(synth_segments_hdf5), "--out", str(out),
        "--module-yaml", str(MODULE_YAML), "--tile-yaml", str(TILE_YAML),
        "--event-id", "101",
    ])
    report = _read_report(out)
    assert [e["event_id"] for e in report["events"]] == ["101"]
