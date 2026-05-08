from pathlib import Path

from pkg_assistant.skills.schemas import LogPattern
from pkg_assistant.core.logs.parser import parse_log


def test_parse_log_classifies_oom_and_progress(tmp_path: Path):
    log = tmp_path / "test.log"
    log.write_text(
        "starting fullsim\n"
        "event_3 processed in 1.2s\n"
        "RuntimeError: CUDA out of memory. Tried to allocate 2.50 GiB\n"
    )
    patterns = [
        LogPattern(
            name="cuda_oom",
            pattern=r"CUDA out of memory.*?allocate (?P<alloc>\d+\.?\d*)\s*GiB",
            error_class="cuda_oom",
            severity="error",
            captures=["alloc"],
        ),
        LogPattern(
            name="event_done",
            pattern=r"event_(?P<event_id>\w+) processed",
            error_class="progress",
            severity="info",
            captures=["event_id"],
        ),
    ]
    report = parse_log(log, patterns)
    assert len(report.matches) == 2
    assert report.first_error_class == "cuda_oom"
    captures = {m.pattern_name: m.captures for m in report.matches}
    assert captures["cuda_oom"]["alloc"] == "2.50"
    assert captures["event_done"]["event_id"] == "3"


def test_parse_log_handles_no_matches(tmp_path: Path):
    log = tmp_path / "clean.log"
    log.write_text("everything fine\n")
    report = parse_log(log, [])
    assert report.matches == []
    assert report.first_error_class is None
