"""Internal: emit agent_interface/skill_schema.json from the pydantic model.

Run via `python -m pkg_assistant.skills._schema_export` to refresh the file.
"""
from __future__ import annotations

import json
from pathlib import Path

from .manifest import SkillManifest

REPO_ROOT = Path(__file__).resolve().parents[3]
TARGET = REPO_ROOT / "agent_interface" / "skill_schema.json"


def build_schema() -> dict:
    return SkillManifest.model_json_schema()


def main() -> None:
    schema = build_schema()
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(json.dumps(schema, indent=2) + "\n")
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
