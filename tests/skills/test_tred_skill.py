from pathlib import Path

import h5py
import numpy as np
import pytest

from pkg_assistant.core.hardware.schemas import GPUInfo, HardwareInfo
from pkg_assistant.skills import loader as skill_loader
from pkg_assistant.skills.runtime import Skill


@pytest.fixture
def tred() -> Skill:
    return skill_loader.load("tred")


@pytest.fixture
def hw() -> HardwareInfo:
    return HardwareInfo(
        cpu_count_logical=8,
        cpu_count_physical=4,
        ram_total_gb=64.0,
        ram_available_gb=32.0,
        gpus=[GPUInfo(index=0, name="A100", total_memory_gb=40.0, free_memory_gb=38.0)],
        platform="test",
        python_version="3.12.0",
    )


@pytest.fixture
def synthetic_hdf5(tmp_path: Path) -> Path:
    path = tmp_path / "input.hdf5"
    with h5py.File(path, "w") as f:
        for eid, n in [("evt_0", 100), ("evt_1", 1000), ("evt_2", 50)]:
            grp = f.create_group(eid)
            grp.create_dataset("deposits", data=np.zeros((n, 4), dtype=np.float32))
    return path


def test_probe_inputs_via_helper_subprocess(tred: Skill, synthetic_hdf5: Path):
    manifest = tred.probe_inputs(synthetic_hdf5)
    assert {e.event_id for e in manifest.events} == {"evt_0", "evt_1", "evt_2"}
    assert manifest.largest_event.event_id == "evt_1"


def test_estimate_resources(tred: Skill, synthetic_hdf5: Path, hw: HardwareInfo):
    manifest = tred.probe_inputs(synthetic_hdf5)
    plan = tred.estimate_resources(manifest, hw)
    assert plan.device == "cuda"
    assert 1 <= plan.batch_size <= 4


def test_render_config_uses_template(tred: Skill, synthetic_hdf5: Path, hw: HardwareInfo, tmp_path: Path):
    manifest = tred.probe_inputs(synthetic_hdf5)
    plan = tred.estimate_resources(manifest, hw)
    out = tmp_path / "config.yaml"
    written = tred.render_config(plan, base={}, out_path=out)
    assert written == out and out.exists()
    text = out.read_text()
    assert "batch_size" in text and "device" in text


def test_build_command_full_run(tred: Skill, tmp_path: Path):
    cfg, inp, out = tmp_path / "c.yaml", tmp_path / "in.hdf5", tmp_path / "o.npz"
    cmd = tred.build_command(cfg, inp, out)
    # Skill ships its own TRED checkout at workspaces/packages/tred/;
    # the command template uses `uv run --project ...` so the engine
    # doesn't need TRED installed in its own venv.
    assert cmd == [
        "uv", "run", "--project", "workspaces/packages/tred",
        "--group", "ndlar",
        "tred",
        "-c", str(cfg), "fullsim", "-i", str(inp), "-o", str(out),
    ]


def test_build_command_with_event_appends_flag(tred: Skill, tmp_path: Path):
    cfg, inp, out = tmp_path / "c.yaml", tmp_path / "in.hdf5", tmp_path / "o.npz"
    cmd = tred.build_command(cfg, inp, out, event_id="evt_1")
    assert cmd[-2:] == ["--event", "evt_1"]


def test_log_patterns_load(tred: Skill):
    names = {p.name for p in tred.log_patterns()}
    assert {"cuda_oom", "tred_event_done", "timeout"} <= names


def test_completed_event_ids_via_log_pattern(tred: Skill, tmp_path: Path):
    log = tmp_path / "run.log"
    log.write_text(
        "starting\n"
        "event_evt_0 processed in 1.0s\n"
        "event evt_1 done\n"
        "event_evt_0 processed again\n"
        "all clear\n"
    )
    ids = tred.completed_event_ids(log)
    assert ids == ["evt_0", "evt_1"]


def test_retry_rules_load(tred: Skill):
    rules = tred.retry_rules()
    assert "cuda_oom" in rules
    assert isinstance(rules["cuda_oom"], list)
