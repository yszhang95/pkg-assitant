from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 1


class InputKind(str, Enum):
    HDF5 = "hdf5"
    DIRECTORY = "directory"
    JSON = "json"
    CUSTOM = "custom"


class CompletionSource(str, Enum):
    LOG_PATTERN = "log_pattern"
    HELPER = "helper"


class InputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: InputKind
    helper: str | None = Field(
        default=None,
        description="Path (relative to skill dir) to a helper script that "
        "emits an InputManifest JSON. Required when no built-in probe "
        "covers the input kind.",
    )


class CommandSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    template: list[str] = Field(
        description="argv template; tokens may contain {config}, {input}, "
        "{output} placeholders."
    )
    event_flag: list[str] | None = Field(
        default=None,
        description="argv suffix appended for single-event test runs; "
        "may contain {event_id}.",
    )


class ConfigSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    template: str = Field(description="Path to a Jinja2 template, relative to skill dir.")
    allowed_fields: list[str] = Field(
        description="Fields the LLM may suggest changes to. Anything else is rejected."
    )


class EstimationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bytes_per_value: int = 4
    feature_dim: int = 1
    overhead_factor: float = 1.0
    max_batch_size: int | None = None
    min_batch_size: int = 1


class CompletionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: CompletionSource = CompletionSource.LOG_PATTERN
    pattern_name: str | None = Field(
        default=None,
        description="Required when source=log_pattern: the LogPattern whose "
        "'event_id' capture lists completed events.",
    )
    helper: str | None = Field(
        default=None,
        description="Required when source=helper: path to a helper that "
        "reads a log and emits {\"completed_event_ids\": [...]} JSON.",
    )

    @model_validator(mode="after")
    def _check_source(self) -> "CompletionSpec":
        if self.source is CompletionSource.LOG_PATTERN and not self.pattern_name:
            raise ValueError("completion.pattern_name is required when source=log_pattern")
        if self.source is CompletionSource.HELPER and not self.helper:
            raise ValueError("completion.helper is required when source=helper")
        return self


class PackageSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    upstream: str | None = None
    language: str = "python"


class SkillManifest(BaseModel):
    """Validated contents of a skill.yaml file. Paths are not yet resolved."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    name: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    description: str
    package: PackageSpec = Field(default_factory=PackageSpec)
    input: InputSpec
    command: CommandSpec
    config: ConfigSpec
    estimation: EstimationSpec = Field(default_factory=EstimationSpec)
    log_patterns_file: str = Field(description="Path to a YAML list of LogPattern dicts.")
    retry_rules_file: str = Field(description="Path to retry rules YAML.")
    completion: CompletionSpec


def load_manifest(skill_dir: Path) -> SkillManifest:
    """Read and validate skill.yaml from a skill directory."""
    yaml_path = skill_dir / "skill.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"missing skill.yaml in {skill_dir}")
    raw = yaml.safe_load(yaml_path.read_text()) or {}
    return SkillManifest.model_validate(raw)
