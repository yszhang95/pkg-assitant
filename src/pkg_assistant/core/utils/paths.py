"""Workspace layout helpers.

The ``workspaces/`` tree groups everything per-skill:

    workspaces/
      packages/<skill>/      upstream package source (e.g. TRED git checkout)
      data/<skill>/          input data files (recommended; not enforced)
      runs/<skill>/          runtime outputs (logs, reports, tmp, configs)
      logs/agent/            global chat-session transcripts

This module is the single place that knows that layout. CLI commands and
agent tools resolve paths through these helpers so future skills don't
reinvent them.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunPaths:
    """Per-skill runtime output directories under ``workspaces/runs/<skill>/``."""

    root: Path
    logs: Path
    reports: Path
    tmp: Path
    configs: Path  # workspaces/runs/<skill>/configs/generated
    jobs: Path     # workspaces/runs/<skill>/jobs — background job JSON files

    def ensure(self) -> None:
        for p in (self.logs, self.reports, self.tmp, self.configs, self.jobs):
            p.mkdir(parents=True, exist_ok=True)


def runs_for(workspace: Path, skill: str) -> RunPaths:
    root = workspace / "runs" / skill
    return RunPaths(
        root=root,
        logs=root / "logs",
        reports=root / "reports",
        tmp=root / "tmp",
        configs=root / "configs/generated",
        jobs=root / "jobs",
    )


def data_for(workspace: Path, skill: str) -> Path:
    return workspace / "data" / skill


def package_for(workspace: Path, skill: str) -> Path:
    return workspace / "packages" / skill


def agent_log_dir(workspace: Path) -> Path:
    return workspace / "logs/agent"
