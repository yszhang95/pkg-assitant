from pkg_assistant.core.completion.checker import check


def test_all_complete():
    r = check(expected=["a", "b"], completed=["b", "a"])
    assert r.all_complete is True
    assert r.missing == []


def test_missing_preserves_expected_order():
    r = check(expected=["a", "b", "c"], completed=["a"])
    assert r.missing == ["b", "c"]
    assert r.all_complete is False


def test_unexpected_detected():
    r = check(expected=["a"], completed=["a", "z"])
    assert r.unexpected == ["z"]
    assert r.all_complete is True
