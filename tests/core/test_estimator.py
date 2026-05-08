from pathlib import Path

from pkg_assistant.skills.schemas import EventDescriptor, InputManifest
from pkg_assistant.core.hardware.schemas import GPUInfo, HardwareInfo
from pkg_assistant.core.planning.estimator import (
    baseline_plan,
    estimate_memory_bytes,
    fit_batch_size,
)


def _hw(with_gpu: bool = True) -> HardwareInfo:
    return HardwareInfo(
        cpu_count_logical=8,
        cpu_count_physical=4,
        ram_total_gb=64.0,
        ram_available_gb=32.0,
        gpus=[GPUInfo(index=0, name="A100", total_memory_gb=40.0, free_memory_gb=38.0)] if with_gpu else [],
        platform="test",
        python_version="3.12.0",
    )


def test_estimate_memory_bytes_linear():
    e = EventDescriptor(event_id="e1", size_metric=1000)
    assert estimate_memory_bytes(e, bytes_per_value=4, feature_dim=1, overhead_factor=2.0) == 8000


def test_fit_batch_size_respects_headroom():
    # 10 GB available, 1 GB per event, 20% headroom -> 8 events
    avail = 10 * 1024**3
    per_event = 1 * 1024**3
    assert fit_batch_size(per_event, avail, headroom=0.2) == 8


def test_fit_batch_size_minimum_one():
    assert fit_batch_size(per_event_bytes=10**12, available_bytes=1.0, headroom=0.0) == 1


def test_baseline_plan_picks_gpu_when_available():
    manifest = InputManifest(input_path=Path("/tmp/x"), events=[EventDescriptor(event_id="e1", size_metric=1000)])
    plan = baseline_plan(manifest, _hw(with_gpu=True), per_event_bytes=1024**3)
    assert plan.device == "cuda"
    assert plan.batch_size >= 1
    assert plan.num_workers >= 1


def test_baseline_plan_falls_back_to_cpu():
    manifest = InputManifest(input_path=Path("/tmp/x"), events=[EventDescriptor(event_id="e1", size_metric=1000)])
    plan = baseline_plan(manifest, _hw(with_gpu=False), per_event_bytes=1024**3)
    assert plan.device == "cpu"
