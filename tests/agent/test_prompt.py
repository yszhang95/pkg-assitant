from pathlib import Path

from pkg_assistant.agent.catalog import CatalogEntry
from pkg_assistant.agent.prompt import build_catalog_section, build_system_prompt


def _entry(name: str, desc: str) -> CatalogEntry:
    return CatalogEntry(name=name, description=desc, skill_dir=Path("/tmp"))


def test_catalog_section_lists_each_skill():
    text = build_catalog_section([_entry("tred", "TRED simulator"), _entry("xyz", "another tool")])
    assert "- tred — TRED simulator" in text
    assert "- xyz — another tool" in text


def test_empty_catalog_handled():
    text = build_catalog_section([])
    assert "(none)" in text


def test_system_prompt_is_deterministic():
    catalog = [_entry("tred", "TRED simulator")]
    a = build_system_prompt(catalog)
    b = build_system_prompt(catalog)
    assert a == b
    assert "pkg-assistant" in a
    assert "tred" in a
    assert "apply_suggestion" in a  # the safety rule names the tool explicitly
