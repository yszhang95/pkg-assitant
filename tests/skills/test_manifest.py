from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from pkg_assistant.skills.manifest import (
    CompletionSource,
    InputKind,
    SkillManifest,
    load_manifest,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _minimal_dict() -> dict:
    return {
        "schema_version": 1,
        "name": "demo",
        "description": "demo skill",
        "input": {"kind": "hdf5", "helper": "scripts/probe.py"},
        "command": {"template": ["mytool", "-c", "{config}", "-i", "{input}", "-o", "{output}"]},
        "config": {"template": "templates/c.j2", "allowed_fields": ["batch_size"]},
        "log_patterns_file": "log_patterns.yaml",
        "retry_rules_file": "retry_rules.yaml",
        "completion": {"source": "log_pattern", "pattern_name": "done"},
    }


def test_minimal_manifest_validates():
    m = SkillManifest.model_validate(_minimal_dict())
    assert m.name == "demo"
    assert m.input.kind is InputKind.HDF5
    assert m.completion.source is CompletionSource.LOG_PATTERN


def test_manifest_rejects_unknown_keys():
    bad = _minimal_dict()
    bad["nonsense"] = True
    with pytest.raises(ValidationError):
        SkillManifest.model_validate(bad)


def test_manifest_rejects_invalid_name():
    bad = _minimal_dict()
    bad["name"] = "Has Spaces"
    with pytest.raises(ValidationError):
        SkillManifest.model_validate(bad)


def test_completion_log_pattern_requires_pattern_name():
    bad = _minimal_dict()
    bad["completion"] = {"source": "log_pattern"}
    with pytest.raises(ValidationError):
        SkillManifest.model_validate(bad)


def test_completion_helper_requires_helper_path():
    bad = _minimal_dict()
    bad["completion"] = {"source": "helper"}
    with pytest.raises(ValidationError):
        SkillManifest.model_validate(bad)


def test_real_tred_skill_validates():
    m = load_manifest(REPO_ROOT / "skills" / "tred")
    assert m.name == "tred"
    assert m.input.kind is InputKind.HDF5
    assert m.input.helper == "scripts/probe_hdf5.py"
    assert m.estimation.max_batch_size == 4
    assert "batch_scheme" in m.config.allowed_fields


def test_exported_json_schema_matches_model():
    schema_path = REPO_ROOT / "agent_interface" / "skill_schema.json"
    if not schema_path.exists():
        pytest.skip("schema not yet exported; run python -m pkg_assistant.skills._schema_export")
    import json
    on_disk = json.loads(schema_path.read_text())
    from_model = SkillManifest.model_json_schema()
    assert on_disk == from_model, (
        "agent_interface/skill_schema.json is stale; "
        "rerun: python -m pkg_assistant.skills._schema_export"
    )
