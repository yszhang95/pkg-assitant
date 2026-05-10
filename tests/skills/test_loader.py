from pathlib import Path

import pytest

from pkg_assistant.skills import loader as skill_loader
from pkg_assistant.skills.runtime import Skill


def test_available_finds_tred():
    names = skill_loader.available()
    assert "tred" in names


def test_load_tred_returns_skill():
    sk = skill_loader.load("tred")
    assert isinstance(sk, Skill)
    assert sk.name == "tred"
    assert "batch_scheme" in sk.allowed_config_fields


def test_load_unknown_skill_raises():
    with pytest.raises(KeyError):
        skill_loader.load("does_not_exist_xyz")


def test_skill_path_env_var(tmp_path: Path, monkeypatch):
    # Build an extra skill on the fly under tmp_path/extra/.
    skill_dir = tmp_path / "extra"
    skill_dir.mkdir()
    (skill_dir / "skill.yaml").write_text(
        "schema_version: 1\n"
        "name: extra\n"
        "description: extra skill for path test\n"
        "input: {kind: hdf5, helper: scripts/p.py}\n"
        "command:\n"
        "  template: ['echo', '{config}', '{input}', '{output}']\n"
        "config:\n"
        "  template: t.j2\n"
        "  allowed_fields: [batch_size]\n"
        "log_patterns_file: lp.yaml\n"
        "retry_rules_file: rr.yaml\n"
        "completion: {source: log_pattern, pattern_name: done}\n"
    )
    monkeypatch.setenv("PKG_ASSISTANT_SKILL_PATH", str(tmp_path))
    assert "extra" in skill_loader.available()
    sk = skill_loader.load("extra")
    assert sk.name == "extra"
