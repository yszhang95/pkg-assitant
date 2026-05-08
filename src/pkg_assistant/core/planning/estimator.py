from __future__ import annotations

from pkg_assistant.skills.schemas import (
    EventDescriptor,
    InputManifest,
    ResourcePlan,
)
from pkg_assistant.core.hardware.schemas import HardwareInfo

VRAM_HEADROOM = 0.15  # reserve 15% of VRAM
RAM_HEADROOM = 0.20  # reserve 20% of RAM


def estimate_memory_bytes(
    event: EventDescriptor,
    bytes_per_value: int,
    feature_dim: int,
    overhead_factor: float,
) -> int:
    """Generic estimator: size_metric * feature_dim * bytes/value * overhead.

    Adapters provide their own cost model; this helper is offered for the
    common case where event memory scales linearly with size.
    """
    return int(event.size_metric * feature_dim * bytes_per_value * overhead_factor)


def fit_batch_size(
    per_event_bytes: int, available_bytes: float, headroom: float
) -> int:
    """Largest batch size that fits under (1 - headroom) * available."""
    if per_event_bytes <= 0:
        return 1
    budget = available_bytes * (1.0 - headroom)
    return max(1, int(budget // per_event_bytes))


def baseline_plan(
    manifest: InputManifest, hw: HardwareInfo, per_event_bytes: int
) -> ResourcePlan:
    """Naive default plan from per-event memory + hardware probe.

    Adapters can call this and then tweak fields, or build their plan
    from scratch.
    """
    if hw.has_gpu:
        # Use the smallest GPU as the limiting factor for now.
        vram_bytes = min(g.total_memory_gb for g in hw.gpus) * 1024**3
        batch = fit_batch_size(per_event_bytes, vram_bytes, VRAM_HEADROOM)
        device = "cuda"
    else:
        ram_bytes = hw.ram_available_gb * 1024**3
        batch = fit_batch_size(per_event_bytes, ram_bytes, RAM_HEADROOM)
        device = "cpu"

    workers = max(1, hw.cpu_count_physical // 2)
    return ResourcePlan(
        batch_size=batch,
        num_workers=workers,
        gpu_memory_ratio=1.0 - VRAM_HEADROOM,
        device=device,
    )
