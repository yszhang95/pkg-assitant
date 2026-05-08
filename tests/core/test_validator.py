import pytest

from pkg_assistant.core.safety.validator import (
    Suggestion,
    ValidationError,
    validate_suggestion,
)


def test_validate_passes_when_all_fields_allowed():
    s = Suggestion(reason="oom", edits=[{"field": "batch_size", "value": 4}])
    validate_suggestion(s, {"batch_size", "precision"})


def test_validate_rejects_forbidden_field():
    s = Suggestion(reason="x", edits=[
        {"field": "batch_size", "value": 4},
        {"field": "secret_field", "value": 1},
    ])
    with pytest.raises(ValidationError) as exc:
        validate_suggestion(s, {"batch_size"})
    assert "secret_field" in str(exc.value)


def test_confidence_default_and_bounds():
    Suggestion(reason="x", edits=[])  # default ok
    with pytest.raises(Exception):
        Suggestion(reason="x", confidence=1.5, edits=[])
