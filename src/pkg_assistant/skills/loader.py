from __future__ import annotations

import os
from pathlib import Path

from .manifest import load_manifest
from .runtime import Skill

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SKILL_ROOTS = [REPO_ROOT / "skills"]


def _roots() -> list[Path]:
    extra = os.environ.get("PKG_ASSISTANT_SKILL_PATH")
    roots = list(DEFAULT_SKILL_ROOTS)
    if extra:
        roots = [Path(p) for p in extra.split(":") if p] + roots
    return roots


def available(roots: list[Path] | None = None) -> list[str]:
    """Names of all valid skills found on the search path."""
    out: list[str] = []
    for root in roots or _roots():
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if (child / "skill.yaml").is_file():
                out.append(child.name)
    seen: set[str] = set()
    return [n for n in out if not (n in seen or seen.add(n))]


def load(name: str, roots: list[Path] | None = None) -> Skill:
    """Locate and load a skill by name."""
    for root in roots or _roots():
        candidate = root / name
        if (candidate / "skill.yaml").is_file():
            manifest = load_manifest(candidate)
            if manifest.name != name:
                raise ValueError(
                    f"skill at {candidate} declares name {manifest.name!r} "
                    f"but lives in directory {name!r}"
                )
            return Skill(manifest, candidate)
    raise KeyError(f"unknown skill {name!r}; searched {[str(r) for r in (roots or _roots())]}")
