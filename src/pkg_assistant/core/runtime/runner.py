from __future__ import annotations

import subprocess
import time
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
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with log_path.open("w", encoding="utf-8") as logf:
        logf.write(f"$ {' '.join(command)}\n")
        logf.flush()
        try:
            proc = subprocess.run(
                command,
                cwd=cwd,
                env=env,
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
