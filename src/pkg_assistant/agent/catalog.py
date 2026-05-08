from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel

from pkg_assistant.skills import loader as skill_loader

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n?", re.DOTALL)


class CatalogEntry(BaseModel):
    name: str
    description: str
    skill_dir: Path

    @property
    def skill_md(self) -> str:
        path = self.skill_dir / "SKILL.md"
        return path.read_text() if path.exists() else ""


def _read_skill_md_frontmatter(skill_dir: Path) -> dict:
    md = skill_dir / "SKILL.md"
    if not md.exists():
        return {}
    text = md.read_text()
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}
    return yaml.safe_load(match.group(1)) or {}


def build() -> list[CatalogEntry]:
    """Discover skills and return a deterministic list of catalog entries."""
    out: list[CatalogEntry] = []
    for name in skill_loader.available():
        skill = skill_loader.load(name)
        fm = _read_skill_md_frontmatter(skill.skill_dir)
        description = fm.get("description") or skill.manifest.description
        out.append(
            CatalogEntry(
                name=skill.name,
                description=description,
                skill_dir=skill.skill_dir,
            )
        )
    return sorted(out, key=lambda e: e.name)
