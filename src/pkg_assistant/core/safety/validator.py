from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class FieldEdit(BaseModel):
    field: str
    value: Any


class Suggestion(BaseModel):
    """Structured config edit proposed by the LLM (or by a retry rule).

    Validated against a skill's `config.allowed_fields` before any apply.
    """

    reason: str
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    edits: list[FieldEdit]


class ValidationError(Exception):
    pass


def validate_suggestion(
    suggestion: Suggestion,
    allowed_fields: set[str] | list[str],
) -> None:
    """Raise ValidationError if any edit targets a field outside allowed_fields."""
    allowed = set(allowed_fields)
    bad = [e.field for e in suggestion.edits if e.field not in allowed]
    if bad:
        raise ValidationError(
            f"suggestion edits forbidden field(s): {bad}; "
            f"allowed: {sorted(allowed)}"
        )
