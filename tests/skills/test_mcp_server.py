"""Integration tests for skills/tred/mcp_server.py.

Calls MCP tool functions directly — FastMCP preserves normal callability.
Tests requiring real workspace files are skipped when those files are absent
so the suite still passes in a clean checkout.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import skills.tred.mcp_server as server

# ── workspace paths from recorded runs ───────────────────────────────────────

_ROOT = Path(__file__).parents[2]
_WS = _ROOT / "workspaces"

_CONFIG = _WS / "runs/tred/configs/generated/config.yaml"
_TEST_LOG = _WS / "runs/tred/logs/test.log"
_RETRY_LOG = _WS / "runs/tred/logs/test.retry.log"
_JOB_FILE = _WS / "runs/tred/jobs/test-latest.json"
_HDF5 = _WS / "data/tred/tred-assitant/MicroProdN1p1_NDLAr_1E18_RHC.convert2h5.nu.0000001.EDEPSIM.hdf5"
_MODULE_YAML = _WS / "packages/tred/tests/nd_geometry/ndlar-module.yaml"
_TILE_YAML = _WS / "packages/tred/tests/nd_geometry/multi_tile_layout-3.0.40.yaml"

_needs_config = pytest.mark.skipif(not _CONFIG.exists(), reason="generated config.yaml not in workspace")
_needs_logs = pytest.mark.skipif(not _TEST_LOG.exists(), reason="test.log not in workspace")
_needs_retry_log = pytest.mark.skipif(not _RETRY_LOG.exists(), reason="test.retry.log not in workspace")
_needs_job = pytest.mark.skipif(not _JOB_FILE.exists(), reason="test-latest.json not in workspace")
_needs_hdf5 = pytest.mark.skipif(not _HDF5.exists(), reason="workspace HDF5 not present")
_needs_geo = pytest.mark.skipif(
    not (_MODULE_YAML.exists() and _TILE_YAML.exists()),
    reason="workspace geometry YAMLs not present",
)


@pytest.fixture(autouse=True)
def patch_workspace(monkeypatch):
    """Point the server's workspace at the real workspace for all tests."""
    monkeypatch.setattr(server, "_WORKSPACE", _WS)


# ── registry ──────────────────────────────────────────────────────────────────

def test_server_registers_expected_tools():
    tools = {t.name for t in server.mcp._tool_manager.list_tools()}
    assert tools == {
        "recommend_config", "run_tred", "poll_job", "diagnose", "apply_suggestion",
        "probe_hdf5", "estimate_memory", "validate_shapes",
    }


# ── validate_shapes ───────────────────────────────────────────────────────────

@_needs_config
def test_validate_shapes_passes_on_generated_config():
    result = server.validate_shapes(config_path=str(_CONFIG))
    assert result.get("ok") is True, f"unexpected failures: {result.get('errors')}"
    assert result["returncode"] == 0


def test_validate_shapes_detects_bad_config(tmp_path):
    bad = tmp_path / "bad.yaml"
    # chunksum_i_shape[0]=7 won't divide chunk_shape[0]=40 or convo_o_shape[0]=8
    bad.write_text(yaml.dump({
        "convo_o_shape": [8, 8, 2048],
        "chunksum_i_shape": [7, 4, 32],
        "chunksum_readout_shape": [1, 1, 120],
        "twindow_max": 4800,
        "npixpersuper": 4,
        "ntickperslice": 32,
    }))
    result = server.validate_shapes(config_path=str(bad))
    assert result.get("ok") is False
    assert result.get("errors") or result["returncode"] != 0


# ── diagnose ──────────────────────────────────────────────────────────────────

@_needs_logs
def test_diagnose_clean_log_has_no_error_class():
    result = server.diagnose(log_path=str(_TEST_LOG))
    assert result["ok"] is True
    # test.log records a successful run — no error-class pattern should match
    assert result["error_class"] is None


@_needs_retry_log
def test_diagnose_retry_log_identifies_cuda_error():
    # test.retry.log contains: RuntimeError: "normal_kernel_cpu" not implemented for 'Long'
    result = server.diagnose(log_path=str(_RETRY_LOG))
    assert result["ok"] is True
    assert result["error_class"] == "cuda_error"
    assert result["error_excerpt"]  # non-empty


# ── poll_job ──────────────────────────────────────────────────────────────────

@_needs_job
def test_poll_job_reads_existing_job_metadata():
    result = server.poll_job(job_file=str(_JOB_FILE))
    assert result["ok"] is True
    assert "pid" in result
    assert "elapsed_s" in result
    # The old job is long finished; pid should not be running
    assert result["running"] is False
    assert result.get("finished_status") is not None


# ── probe_hdf5 ────────────────────────────────────────────────────────────────

@_needs_hdf5
def test_probe_hdf5_returns_events():
    result = server.probe_hdf5(input_path=str(_HDF5))
    assert result["returncode"] == 0
    events = result.get("events", [])
    assert len(events) > 0
    # Each event has event_id and size_metric
    for evt in events[:3]:
        assert "event_id" in evt
        assert "size_metric" in evt
        assert evt["size_metric"] > 0


# ── estimate_memory ───────────────────────────────────────────────────────────

@_needs_hdf5
@_needs_geo
def test_estimate_memory_returns_stage_breakdown():
    result = server.estimate_memory(
        input_path=str(_HDF5),
        module_yaml=str(_MODULE_YAML),
        tile_yaml=str(_TILE_YAML),
    )
    assert result["returncode"] == 0
    # Should include per-event records with stage_bytes
    events = result.get("events", [])
    assert len(events) > 0
    first = events[0]
    assert "stage_bytes" in first
    assert "effq" in first["stage_bytes"]
    assert "convo" in first["stage_bytes"]
    assert "peak_bytes" in first


@_needs_hdf5
@_needs_geo
@_needs_config
def test_estimate_memory_with_rendered_config():
    result = server.estimate_memory(
        input_path=str(_HDF5),
        module_yaml=str(_MODULE_YAML),
        tile_yaml=str(_TILE_YAML),
        config_path=str(_CONFIG),
    )
    assert result["returncode"] == 0
    summary = result.get("summary", {})
    assert "max_peak_bytes" in summary
    assert summary["max_peak_bytes"] > 0
