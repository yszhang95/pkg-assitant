from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel

from pkg_assistant.skills.schemas import LogPattern


class LogMatch(BaseModel):
    pattern_name: str
    error_class: str
    severity: str
    line_no: int
    line: str
    captures: dict[str, str]


class LogReport(BaseModel):
    log_path: Path
    matches: list[LogMatch]

    @property
    def errors(self) -> list[LogMatch]:
        return [m for m in self.matches if m.severity == "error"]

    @property
    def first_error_class(self) -> str | None:
        for m in self.matches:
            if m.severity == "error":
                return m.error_class
        return None


def _compile(patterns: Iterable[LogPattern]) -> list[tuple[LogPattern, re.Pattern[str]]]:
    return [(p, re.compile(p.pattern)) for p in patterns]


def parse_log(log_path: Path, patterns: Iterable[LogPattern]) -> LogReport:
    """Stream a log file and emit matches against adapter-supplied patterns."""
    compiled = _compile(patterns)
    matches: list[LogMatch] = []
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            for pattern, rx in compiled:
                m = rx.search(line)
                if not m:
                    continue
                captures = {k: v for k, v in (m.groupdict() or {}).items() if v is not None}
                matches.append(
                    LogMatch(
                        pattern_name=pattern.name,
                        error_class=pattern.error_class,
                        severity=pattern.severity,
                        line_no=i,
                        line=line.rstrip("\n"),
                        captures=captures,
                    )
                )
    return LogReport(log_path=log_path, matches=matches)
