from pkg_assistant.agent.catalog import build


def test_catalog_includes_tred_with_description():
    entries = build()
    by_name = {e.name: e for e in entries}
    assert "tred" in by_name
    e = by_name["tred"]
    # SKILL.md frontmatter description should win, or fall back to manifest description
    assert "TRED" in e.description or "tred" in e.description.lower()


def test_catalog_is_sorted():
    entries = build()
    names = [e.name for e in entries]
    assert names == sorted(names)
