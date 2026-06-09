#!/usr/bin/env python3
"""MCP server for the tred skill.

Thin wrapper — delegates to the existing pkg-assistant tool dispatch and
skill scripts. No existing scripts are modified.

Run:
    python skills/tred/mcp_server.py                    # stdio (default)
    TRED_MCP_WORKSPACE=/path/to/ws python skills/tred/mcp_server.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from pkg_assistant.agent.tools import ToolDeps, dispatch

_SKILL = "tred"
_WORKSPACE = Path(os.environ.get("TRED_MCP_WORKSPACE", "workspaces"))
_SCRIPTS = Path(__file__).parent / "scripts"


def _deps() -> ToolDeps:
    return ToolDeps(workspace=_WORKSPACE)


def _run_script(name: str, args: list[str]) -> dict[str, Any]:
    """Invoke a skill script using the --in/--out helper protocol."""
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        out_path = Path(f.name)
    try:
        r = subprocess.run(
            [sys.executable, str(_SCRIPTS / name), *args, "--out", str(out_path)],
            capture_output=True, text=True, timeout=120,
        )
        data: dict[str, Any] = {}
        if out_path.exists() and out_path.stat().st_size:
            data = json.loads(out_path.read_text())
        if r.returncode != 0:
            data.setdefault("ok", False)
            data.setdefault("error", r.stderr.strip()[-500:])
        data["returncode"] = r.returncode
        return data
    finally:
        out_path.unlink(missing_ok=True)


mcp = FastMCP(
    "tred",
    instructions=(Path(__file__).parent / "SKILL.md").read_text(),
)


# ── core tools ────────────────────────────────────────────────────────────────

@mcp.tool()
def recommend_config(
    input_path: str,
    uncorr_noise_e: float | None = None,
    thres_noise_e: float | None = None,
    reset_noise_e: float | None = None,
    threshold_e: float | None = None,
    module_yaml: str | None = None,
    tile_yaml: str | None = None,
    response: str | None = None,
    gpu_bytes: int | None = None,
    config_path: str | None = None,
    event_list: list[int] | None = None,
) -> dict:
    """Generate a complete, validated config.yaml for tred fullsim.

    Auto-discovers geometry YAMLs, response NPZ, and GPU memory.
    Returns config_path, memory_summary (per-stage bytes vs GPU budget),
    and the exact run command to use next.
    """
    return dispatch("recommend_config", {
        "skill": _SKILL,
        "input_path": input_path,
        "uncorr_noise_e": uncorr_noise_e,
        "thres_noise_e": thres_noise_e,
        "reset_noise_e": reset_noise_e,
        "threshold_e": threshold_e,
        "module_yaml": module_yaml,
        "tile_yaml": tile_yaml,
        "response": response,
        "gpu_bytes": gpu_bytes,
        "config_path": config_path,
        "event_list": event_list,
    }, _deps())


@mcp.tool()
def run_tred(
    input_path: str,
    config_path: str,
    output_path: str | None = None,
    log_path: str | None = None,
) -> dict:
    """Launch tred fullsim as a background job. Returns immediately with pid/job_id.

    Use poll_job to track progress. Call recommend_config first to produce config_path.
    """
    return dispatch("run", {
        "skill": _SKILL,
        "input_path": input_path,
        "config_path": config_path,
        "output_path": output_path,
        "log_path": log_path,
    }, _deps())


@mcp.tool()
def poll_job(job_file: str | None = None) -> dict:
    """Check status of the most recent tred run.

    Returns: running (bool), elapsed_s, last 25 log lines, finished_status when done.
    """
    return dispatch("poll_job", {
        "skill": _SKILL,
        "log_name": "run",
        "job_file": job_file,
    }, _deps())


@mcp.tool()
def diagnose(log_path: str) -> dict:
    """Parse a tred log after failure.

    Returns error_class, error excerpt, matching retry rules, and allowed_fields
    so a fix can be proposed via apply_suggestion.
    """
    return dispatch("diagnose", {
        "skill": _SKILL,
        "log_path": log_path,
    }, _deps())


@mcp.tool()
def apply_suggestion(
    config_path: str,
    edits: list[dict],
    reason: str = "",
    confirmed: bool = False,
) -> dict:
    """Apply config field edits (only allowed_fields accepted).

    Call with confirmed=False first to preview; only set confirmed=True
    after the user explicitly approves.
    """
    return dispatch("apply_suggestion", {
        "skill": _SKILL,
        "config_path": config_path,
        "edits": edits,
        "reason": reason,
        "confirmed": confirmed,
    }, _deps())


# ── drilldown tools ───────────────────────────────────────────────────────────

@mcp.tool()
def probe_hdf5(input_path: str) -> dict:
    """List events in an NDLAr-steps HDF5 file (event_id and row count per event)."""
    return _run_script("probe_hdf5.py", ["--in", input_path])


@mcp.tool()
def estimate_memory(
    input_path: str,
    module_yaml: str,
    tile_yaml: str,
    config_path: str | None = None,
    response: str | None = None,
    gpu_bytes: int | None = None,
    event_id: str | None = None,
) -> dict:
    """Per-event stage-aware GPU memory report.

    Reports peak bytes for effq, chunksum_q, convo, chunksum_i, chunksum_readout,
    fits_in_gpu flag, and recommended batch_scheme adjustments.
    """
    args = ["--in", input_path, "--module-yaml", module_yaml, "--tile-yaml", tile_yaml]
    if config_path:
        args += ["--config", config_path]
    if response:
        args += ["--response", response]
    if gpu_bytes is not None:
        args += ["--gpu-bytes", str(gpu_bytes)]
    if event_id:
        args += ["--event-id", event_id]
    return _run_script("estimate_memory.py", args)


@mcp.tool()
def validate_shapes(
    config_path: str,
    response: str | None = None,
    nimperpix: int | None = None,
) -> dict:
    """Verify tred config shape constraints offline (divisibility, convo bounds).

    Returns ok=True/False plus a list of violations. Use after hand-editing a config.
    validate_shapes uses --in as the config path in helper-protocol mode.
    """
    args = ["--in", config_path]
    if response:
        args += ["--response", response]
    if nimperpix is not None:
        args += ["--nimperpix", str(nimperpix)]
    return _run_script("validate_shapes.py", args)


if __name__ == "__main__":
    mcp.run()
