from pathlib import Path

import h5py
import numpy as np
import pytest

from pkg_assistant.agent import tools as tools_mod
from pkg_assistant.agent.catalog import build as build_catalog


@pytest.fixture
def deps(tmp_path: Path) -> tools_mod.ToolDeps:
    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True)
    return tools_mod.ToolDeps(workspace=workspace)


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
    # batch_scheme is TRED's actual memory knob (list [raster_chunk, convo_chunk]);
    # batch_size is engine-only and was removed from allowed_fields.
    assert "batch_scheme" in out["allowed_fields"]
    assert "batch_size" not in out["allowed_fields"]
    assert "precision" not in out["allowed_fields"]


def test_describe_unknown_skill_returns_error(deps):
    out = tools_mod.dispatch("describe_skill", {"skill": "nope"}, deps)
    assert out["ok"] is False


def test_get_hardware(deps):
    out = tools_mod.dispatch("get_hardware", {}, deps)
    assert out["ok"]
    assert "cpu_count_logical" in out["hardware"]


def test_plan_writes_config_and_expected(deps, hdf5):
    from pkg_assistant.core.utils.paths import runs_for
    out = tools_mod.dispatch("plan", {"skill": "tred", "input_path": str(hdf5)}, deps)
    assert out["ok"], out
    assert out["largest_event_id"] == "evt_1"
    assert Path(out["config_path"]).exists()
    paths = runs_for(deps.workspace, "tred")
    assert (paths.reports / "expected_events.json").exists()
    assert Path(out["config_path"]) == paths.configs / "config.yaml"


def test_recommend_config_tool_exists_in_specs():
    specs = tools_mod.build_tool_specs(build_catalog())
    by_name = {s["function"]["name"]: s for s in specs}
    assert "recommend_config" in by_name
    props = by_name["recommend_config"]["function"]["parameters"]["properties"]
    # The CLI noise inputs are in electrons; the YAML stores ke-.
    for k in ("uncorr_noise_e", "thres_noise_e", "reset_noise_e"):
        assert k in props
        assert "electrons" in props[k]["description"].lower()


@pytest.mark.parametrize("path_suffix", ["", "."], ids=["clean", "trailing_period"])
def test_recommend_config_dispatches_to_skill_helper(deps, tmp_path: Path, path_suffix: str):
    """The agent's recommend_config tool subprocess-invokes the skill's
    own scripts/recommend_config.py. We synthesise a 2x2-compatible
    NDLAr-segments HDF5 and a stub response NPZ next to it; the tool
    should auto-discover both, write a config, and round-trip stdout
    paths to the agent.

    path_suffix="" tests the clean path; path_suffix="." simulates the LLM
    appending a sentence-ending period to the filename, which must be stripped."""
    # Synthetic input: 200 segments inside 2x2 TPC 0 (covers /tests/playground geometry).
    SEG_DTYPE = np.dtype([
        ("event_id", "<u4"), ("vertex_id", "<i8"),
        ("segment_id", "<i4"), ("traj_id", "<i4"), ("file_traj_id", "<i4"),
        ("pdg_id", "<i4"), ("pixel_plane", "<i4"),
        ("x_start", "<f4"), ("y_start", "<f4"), ("z_start", "<f4"),
        ("x_end", "<f4"),   ("y_end", "<f4"),   ("z_end", "<f4"),
        ("dE", "<f4"), ("dEdx", "<f4"),
        ("t", "<f4"), ("t_start", "<f4"), ("t_end", "<f4"),
        ("t0", "<f8"), ("t0_start", "<f8"), ("t0_end", "<f8"),
        ("dx", "<f4"), ("long_diff", "<f4"), ("tran_diff", "<f4"),
        ("n_electrons", "<f4"), ("n_photons", "<f4"),
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
    ])
    rng = np.random.default_rng(7)
    n = 200
    rows = np.zeros(n, dtype=SEG_DTYPE)
    rows["event_id"] = 13
    rows["x_start"] = rng.uniform(8, 28, n);  rows["x_end"] = rows["x_start"] + 0.05
    rows["y_start"] = rng.uniform(-2.5, 2.5, n); rows["y_end"] = rows["y_start"] + 0.05
    rows["z_start"] = rng.uniform(31, 36, n); rows["z_end"] = rows["z_start"] + 0.05
    rows["dE"] = 0.05; rows["dEdx"] = 1.0; rows["dx"] = 0.05 * np.sqrt(3)
    inp = tmp_path / "input.hdf5"
    with h5py.File(inp, "w") as f:
        f.create_dataset("segments", data=rows)
    # Synthetic response NPZ next to the input.
    np.savez(
        tmp_path / "response.npz",
        response=np.zeros((45, 45, 1400), dtype=np.float64),
        npath=np.array(10, dtype=np.int32),
        time_tick=np.array(0.05, dtype=np.float64),
        drift_length=np.array(10.431, dtype=np.float64),
        bin_size=np.array(0.04434, dtype=np.float64),
    )
    # Force the helper to use the bundled 2x2 geometry (auto-discovery
    # would otherwise walk up tmp_path and find none).
    REPO = Path(__file__).resolve().parents[2]
    PLAY = REPO / "workspaces" / "packages" / "tred" / "tests" / "playground"
    out = tools_mod.dispatch(
        "recommend_config",
        {
            "skill": "tred",
            "input_path": str(inp) + path_suffix,
            "module_yaml": str(PLAY / "2x2_mod2mod_variation.yaml"),
            "tile_yaml":   str(PLAY / "multi_tile_layout-2.4.16.yaml"),
            "uncorr_noise_e": 500.0,
            "thres_noise_e":  650.0,
            "reset_noise_e":  900.0,
        },
        deps,
    )
    assert out["ok"], out
    cfg = Path(out["config_path"])
    assert cfg.exists()
    text = cfg.read_text()
    # Field names match TRED's `config.get(...)` keys, units are ke-.
    assert "uncorr_noise: 0.5" in text
    assert "thres_noise: 0.65" in text
    assert "reset_noise: 0.9" in text
    # The helper's stderr_tail is forwarded so the agent can show the
    # exact `tred ...` run command to the user.
    assert "uv run --project workspaces/packages/tred tred" in out["stderr_tail"]


def test_apply_suggestion_rejects_forbidden_field(deps, tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("runtime:\n  batch_size: 4\n  device: cpu\n")
    out = tools_mod.dispatch("apply_suggestion", {
        "skill": "tred",
        "config_path": str(cfg),
        "edits": [{"field": "secret_field", "value": 9}],
        "confirmed": True,
    }, deps)
    assert out["ok"] is False
    assert "secret_field" in out["error"] or "forbidden" in out["error"]


def test_apply_suggestion_rejects_engine_only_field(deps, tmp_path):
    """Engine knobs (num_workers / batch_size / timeout_s / ...) are no
    longer in TRED's allowed_fields — only `device` from ResourcePlan
    survives, because it's the only runtime field TRED actually reads.
    """
    cfg = tmp_path / "c.yaml"
    cfg.write_text("device: cpu\n")
    out = tools_mod.dispatch("apply_suggestion", {
        "skill": "tred",
        "config_path": str(cfg),
        "reason": "cpu_memory",
        "edits": [{"field": "num_workers", "value": 2}],
    }, deps)
    assert out["ok"] is False
    assert "num_workers" in out["error"] or "forbidden" in out["error"]


def test_apply_suggestion_preview_for_device(deps, tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("device: cuda\n")
    out = tools_mod.dispatch("apply_suggestion", {
        "skill": "tred",
        "config_path": str(cfg),
        "reason": "cuda_error",
        "edits": [{"field": "device", "value": "cpu"}],
    }, deps)
    assert out["ok"]
    assert out["applied"] is False
    assert out["requires_approval"] is True
    # Config untouched
    assert "device: cuda" in cfg.read_text()


def test_apply_suggestion_applies_device_when_confirmed(deps, tmp_path):
    """`device` is the surviving ResourcePlan field; it lands at top-level
    (TRED reads it there) — there is no longer a `runtime:` block."""
    cfg = tmp_path / "c.yaml"
    cfg.write_text("device: cuda\n")
    out = tools_mod.dispatch("apply_suggestion", {
        "skill": "tred",
        "config_path": str(cfg),
        "reason": "cuda_error",
        "edits": [{"field": "device", "value": "cpu"}],
        "confirmed": True,
    }, deps)
    assert out["ok"]
    assert out["applied"] is True
    rendered = cfg.read_text()
    assert "device: cpu" in rendered
    assert "runtime:" not in rendered


def test_apply_suggestion_applies_tred_field_when_confirmed(deps, tmp_path):
    """TRED top-level fields (batch_scheme) land as flat YAML keys."""
    cfg = tmp_path / "c.yaml"
    # Flat config as written by recommend_config.py: no 'runtime:' block.
    cfg.write_text("batch_scheme: [100, 50]\ndevice: cuda\nresponse_path: /tmp/r.npz\n")
    out = tools_mod.dispatch("apply_suggestion", {
        "skill": "tred",
        "config_path": str(cfg),
        "reason": "OOM — reduce raster chunk",
        "edits": [{"field": "batch_scheme", "value": [50, 25]}],
        "confirmed": True,
    }, deps)
    assert out["ok"]
    assert out["applied"] is True
    rendered = cfg.read_text()
    # batch_scheme updated in flat section; response_path preserved
    assert "[50, 25]" in rendered
    assert "response_path" in rendered
