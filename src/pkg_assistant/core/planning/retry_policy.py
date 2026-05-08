from __future__ import annotations

from typing import Any

from pkg_assistant.skills.schemas import ResourcePlan


def _coerce_numeric(field: str, value: Any) -> float | int:
    if isinstance(value, bool):
        raise TypeError(f"{field} cannot be boolean")
    if isinstance(value, (int, float)):
        return value
    raise TypeError(f"{field} is not numeric: {value!r}")


def apply_action(plan: ResourcePlan, action: dict) -> ResourcePlan:
    """Apply a single retry action to a plan, returning a new plan.

    Action shape:
        {"op": "scale", "field": "batch_size", "factor": 0.5, "min": 1}
        {"op": "set",   "field": "precision",  "value": "fp16"}
    """
    op = action.get("op")
    field = action.get("field")
    if not op or not field:
        raise ValueError(f"action missing op/field: {action!r}")
    if not hasattr(plan, field):
        raise ValueError(f"unknown plan field {field!r}")

    new = plan.model_copy(deep=True)

    if op == "set":
        if "value" not in action:
            raise ValueError("set action missing 'value'")
        setattr(new, field, action["value"])
        return new

    if op == "scale":
        factor = action.get("factor")
        if factor is None:
            raise ValueError("scale action missing 'factor'")
        cur = _coerce_numeric(field, getattr(new, field))
        next_val: float | int = cur * factor
        # Preserve int-ness for fields that started as int
        if isinstance(cur, int):
            next_val = max(1, int(next_val))
        if "min" in action:
            next_val = max(next_val, action["min"])
        if "max" in action:
            next_val = min(next_val, action["max"])
        setattr(new, field, next_val)
        return new

    raise ValueError(f"unknown retry op: {op!r}")


def apply_for_error_class(
    plan: ResourcePlan,
    error_class: str,
    rules: dict[str, list[dict]],
) -> ResourcePlan | None:
    """Apply all actions for an error_class. Returns None if no rule matches."""
    actions = rules.get(error_class)
    if not actions:
        return None
    new = plan
    for action in actions:
        new = apply_action(new, action)
    return new
