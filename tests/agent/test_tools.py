from pathlib import Path

import h5py
import numpy as np
import pytest

from pkg_assistant.agent import tools as tools_mod
from pkg_assistant.agent.catalog import build as build_catalog


@pytest.fixture
def deps(tmp_path: Path) -> tools_mod.ToolDeps:
    workspace = tmp_path / "ws"
    config_dir = tmp_path / "cfg"
    (workspace / "logs").mkdir(parents=True)
    (workspace / "reports").mkdir(parents=True)
    (workspace / "tmp").mkdir(parents=True)
    config_dir.mkdir(parents=True)
    return tools_mod.ToolDeps(workspace=workspace, config_dir=config_dir)


@pytest.fixture
def hdf5(tmp_path: Path) -> Path:
    p = tmp_path / "in.hdf5"
    with h5py.File(p, "w") as f:
        for eid, n in [("evt_0", 50), ("evt_1", 200)]:
            g = f.create_group(eid)
            g.create_dataset("d", data=np.zeros((n, 4), dtype=np.float32))
    return p


def test_tool_specs_skill_enum_includes_tred():
    specs = tools_mod.build_tool_specs(build_catalog())
    by_name = {s["function"]["name"]: s for s in specs}
    desc = by_name["describe_skill"]
    assert "tred" in desc["function"]["parameters"]["properties"]["skill"]["enum"]


def test_dispatch_unknown_tool_returns_error(deps):
    out = tools_mod.dispatch("not_a_real_tool", {}, deps)
    assert out["ok"] is False
    assert "unknown tool" in out["error"]


def test_list_skills_returns_tred(deps):
    out = tools_mod.dispatch("list_skills", {}, deps)
    assert out["ok"]
    names = {s["name"] for s in out["skills"]}
    assert "tred" in names


def test_describe_skill_returns_allowed_fields(deps):
    out = tools_mod.dispatch("describe_skill", {"skill": "tred"}, deps)
    assert out["ok"]
    assert "batch_size" in out["allowed_fields"]


def test_describe_unknown_skill_returns_error(deps):
    out = tools_mod.dispatch("describe_skill", {"skill": "nope"}, deps)
    assert out["ok"] is False


def test_get_hardware(deps):
    out = tools_mod.dispatch("get_hardware", {}, deps)
    assert out["ok"]
    assert "cpu_count_logical" in out["hardware"]


def test_plan_writes_config_and_expected(deps, hdf5):
    out = tools_mod.dispatch("plan", {"skill": "tred", "input_path": str(hdf5)}, deps)
    assert out["ok"], out
    assert out["largest_event_id"] == "evt_1"
    assert Path(out["config_path"]).exists()
    assert (deps.workspace / "reports/expected_events.json").exists()


def test_apply_suggestion_rejects_forbidden_field(deps):
    cfg = deps.config_dir / "c.yaml"
    cfg.write_text("runtime:\n  batch_size: 4\n  device: cpu\n")
    out = tools_mod.dispatch("apply_suggestion", {
        "skill": "tred",
        "config_path": str(cfg),
        "edits": [{"field": "secret_field", "value": 9}],
        "confirmed": True,
    }, deps)
    assert out["ok"] is False
    assert "secret_field" in out["error"] or "forbidden" in out["error"]


def test_apply_suggestion_preview_when_unconfirmed(deps):
    cfg = deps.config_dir / "c.yaml"
    cfg.write_text("runtime:\n  batch_size: 4\n  device: cpu\n")
    out = tools_mod.dispatch("apply_suggestion", {
        "skill": "tred",
        "config_path": str(cfg),
        "reason": "OOM",
        "edits": [{"field": "batch_size", "value": 2}],
    }, deps)
    assert out["ok"]
    assert out["applied"] is False
    assert out["requires_approval"] is True
    # Config untouched
    assert "batch_size: 4" in cfg.read_text()


def test_apply_suggestion_applies_when_confirmed(deps):
    cfg = deps.config_dir / "c.yaml"
    cfg.write_text("runtime:\n  batch_size: 4\n  device: cpu\n")
    out = tools_mod.dispatch("apply_suggestion", {
        "skill": "tred",
        "config_path": str(cfg),
        "reason": "OOM",
        "edits": [{"field": "batch_size", "value": 2}],
        "confirmed": True,
    }, deps)
    assert out["ok"]
    assert out["applied"] is True
    assert "batch_size: 2" in cfg.read_text()
