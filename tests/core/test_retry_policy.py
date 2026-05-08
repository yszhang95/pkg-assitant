import pytest

from pkg_assistant.core.planning.retry_policy import (
    apply_action,
    apply_for_error_class,
)
from pkg_assistant.skills.schemas import ResourcePlan


def test_set_overrides_field():
    plan = ResourcePlan(precision="fp32")
    new = apply_action(plan, {"op": "set", "field": "precision", "value": "fp16"})
    assert new.precision == "fp16"
    assert plan.precision == "fp32"  # original untouched


def test_scale_int_field_floors_to_one():
    plan = ResourcePlan(batch_size=1)
    new = apply_action(plan, {"op": "scale", "field": "batch_size", "factor": 0.4})
    assert new.batch_size == 1


def test_scale_int_field_halves():
    plan = ResourcePlan(batch_size=8)
    new = apply_action(plan, {"op": "scale", "field": "batch_size", "factor": 0.5})
    assert new.batch_size == 4


def test_scale_respects_max():
    plan = ResourcePlan(timeout_s=1000)
    new = apply_action(plan, {"op": "scale", "field": "timeout_s", "factor": 1000.0, "max": 86400})
    assert new.timeout_s == 86400


def test_unknown_field_raises():
    with pytest.raises(ValueError):
        apply_action(ResourcePlan(), {"op": "set", "field": "nonexistent", "value": 1})


def test_unknown_op_raises():
    with pytest.raises(ValueError):
        apply_action(ResourcePlan(), {"op": "nope", "field": "batch_size"})


def test_apply_for_error_class_chains_actions():
    plan = ResourcePlan(batch_size=8, precision="fp32")
    rules = {
        "cuda_oom": [
            {"op": "scale", "field": "batch_size", "factor": 0.5, "min": 1},
            {"op": "set", "field": "precision", "value": "fp16"},
        ]
    }
    new = apply_for_error_class(plan, "cuda_oom", rules)
    assert new is not None
    assert new.batch_size == 4
    assert new.precision == "fp16"


def test_apply_for_error_class_returns_none_when_no_rule():
    new = apply_for_error_class(ResourcePlan(), "no_such_class", {"cuda_oom": []})
    assert new is None
