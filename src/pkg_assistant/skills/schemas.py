from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class EventDescriptor(BaseModel):
    """Per-event metadata extracted from a package's input file."""

    event_id: str
    size_metric: float = Field(
        description="Scalar that ranks event 'largeness' (e.g. number of "
        "deposits, voxel count, sample length)."
    )
    extra: dict[str, Any] = Field(default_factory=dict)


class InputManifest(BaseModel):
    """Result of probing an input file. Helper scripts emit this shape as JSON."""

    input_path: Path
    events: list[EventDescriptor]
    extra: dict[str, Any] = Field(default_factory=dict)

    @property
    def event_ids(self) -> list[str]:
        return [e.event_id for e in self.events]

    @property
    def largest_event(self) -> EventDescriptor:
        if not self.events:
            raise ValueError("InputManifest has no events")
        return max(self.events, key=lambda e: e.size_metric)


class ResourcePlan(BaseModel):
    """Concrete resource budget the runner will request from the package."""

    batch_size: int = 1
    num_workers: int = 1
    gpu_memory_ratio: float = 0.9
    precision: str = "fp32"
    timeout_s: int = 3600
    cache_size: int | None = None
    device: str = "auto"
    extra: dict[str, Any] = Field(default_factory=dict)


class LogPattern(BaseModel):
    """Single regex-based log classifier."""

    name: str
    pattern: str
    error_class: str = "unknown"
    severity: str = "error"
    captures: list[str] = Field(default_factory=list)


class ExecutionResult(BaseModel):
    return_code: int
    log_path: Path
    duration_s: float
    success: bool
