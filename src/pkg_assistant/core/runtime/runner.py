from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pkg_assistant.skills.schemas import ExecutionResult


def run(
    command: list[str],
    log_path: Path,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int | None = None,
) -> ExecutionResult:
    """Run `command`, tee combined stdout/stderr to `log_path`, return result.

    The runner does not retry, parse, or interpret logs — those concerns
    belong to the orchestrator and the log parser.
    """
    merged_env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    if env:
        merged_env.update(env)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as logf:
        logf.write(f"$ {' '.join(command)}\n")
        logf.flush()
        try:
            proc = subprocess.run(
                command,
                cwd=cwd,
                env=merged_env,
                stdout=logf,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
                check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            logf.write("\n[runner] timeout exceeded\n")
            rc = 124
    duration = time.monotonic() - start
    return ExecutionResult(
        return_code=rc,
        log_path=log_path,
        duration_s=duration,
        success=(rc == 0),
    )


@dataclass
class BackgroundJob:
    job_id: str
    pid: int
    log_path: Path
    job_file: Path
    started_at: float
    command: list[str] = field(default_factory=list)


def run_background(
    command: list[str],
    log_path: Path,
    job_file: Path,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    extra: dict | None = None,
) -> BackgroundJob:
    """Start `command` as a background process; return immediately.

    Writes a job descriptor JSON to `job_file` so `poll_job` can track it.
    `extra` is merged into the job JSON for caller-specific metadata (e.g. event_id).
    """
    merged_env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    if env:
        merged_env.update(env)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    job_file.parent.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_id = f"job-{stamp}"

    logf = log_path.open("w", encoding="utf-8")
    logf.write(f"$ {' '.join(command)}\n")
    logf.flush()

    proc = subprocess.Popen(
        command,
        cwd=cwd,
        env=merged_env,
        stdout=logf,
        stderr=subprocess.STDOUT,
        start_new_session=True,  # own session → immune to SIGHUP on terminal close
    )
    logf.close()  # parent's copy no longer needed; child inherited its own fd

    started_at = time.time()
    descriptor: dict = {
        "job_id": job_id,
        "pid": proc.pid,
        "log_path": str(log_path),
        "command": command,
        "started_at": started_at,
        **(extra or {}),
    }
    job_file.write_text(json.dumps(descriptor, indent=2))

    return BackgroundJob(
        job_id=job_id,
        pid=proc.pid,
        log_path=log_path,
        job_file=job_file,
        started_at=started_at,
        command=command,
    )
