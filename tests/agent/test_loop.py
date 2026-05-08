"""Loop test with a fake LLM client that returns canned responses."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from pkg_assistant.agent import loop as loop_mod
from pkg_assistant.agent import tools as tools_mod


@dataclass
class _FakeFunction:
    name: str
    arguments: str


@dataclass
class _FakeToolCall:
    id: str
    function: _FakeFunction


@dataclass
class _FakeMessage:
    content: str | None = None
    tool_calls: list[_FakeToolCall] = field(default_factory=list)


@dataclass
class _FakeChoice:
    message: _FakeMessage


@dataclass
class _FakeResponse:
    choices: list[_FakeChoice]


class _FakeClient:
    """Returns the next canned message on each call."""

    def __init__(self, scripted: list[_FakeMessage]):
        self._scripted = list(scripted)
        self.calls: list[dict[str, Any]] = []

    def chat_complete(self, messages, tools):
        self.calls.append({"n_messages": len(messages), "n_tools": len(tools)})
        msg = self._scripted.pop(0)
        return _FakeResponse(choices=[_FakeChoice(message=msg)])


@pytest.fixture
def deps(tmp_path: Path) -> tools_mod.ToolDeps:
    ws = tmp_path / "ws"
    cfg = tmp_path / "cfg"
    (ws / "logs").mkdir(parents=True)
    (ws / "reports").mkdir(parents=True)
    (ws / "tmp").mkdir(parents=True)
    cfg.mkdir(parents=True)
    return tools_mod.ToolDeps(workspace=ws, config_dir=cfg)


def test_loop_returns_assistant_text_when_no_tool_calls(deps):
    client = _FakeClient(scripted=[_FakeMessage(content="hello, world")])
    session = loop_mod.AgentSession(client=client, deps=deps)
    reply = session.send("hi")
    assert reply == "hello, world"
    assert client.calls and client.calls[0]["n_messages"] == 2  # system + user


def test_loop_dispatches_tool_calls_then_returns_final(deps):
    # Round 1: model calls list_skills.
    # Round 2: model returns a final message that mentions tred.
    tc = _FakeToolCall(
        id="call_1",
        function=_FakeFunction(name="list_skills", arguments=json.dumps({})),
    )
    client = _FakeClient(scripted=[
        _FakeMessage(content=None, tool_calls=[tc]),
        _FakeMessage(content="we have tred"),
    ])
    session = loop_mod.AgentSession(client=client, deps=deps)
    reply = session.send("what do you have")
    assert reply == "we have tred"

    # Verify the loop appended a tool message between the two assistant turns.
    roles = [m["role"] for m in session.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    tool_payload = json.loads(session.messages[3]["content"])
    assert tool_payload["ok"] is True
    assert {s["name"] for s in tool_payload["skills"]} >= {"tred"}


def test_loop_handles_invalid_json_args(deps):
    tc = _FakeToolCall(
        id="call_2",
        function=_FakeFunction(name="list_skills", arguments="{not valid json"),
    )
    client = _FakeClient(scripted=[
        _FakeMessage(content=None, tool_calls=[tc]),
        _FakeMessage(content="recovered"),
    ])
    session = loop_mod.AgentSession(client=client, deps=deps)
    reply = session.send("...")
    assert reply == "recovered"
    tool_payload = json.loads(session.messages[3]["content"])
    assert tool_payload["ok"] is False
    assert "invalid JSON" in tool_payload["error"]


def test_loop_writes_transcript(deps, tmp_path: Path):
    transcript = tmp_path / "log.jsonl"
    client = _FakeClient(scripted=[_FakeMessage(content="ok")])
    session = loop_mod.AgentSession(client=client, deps=deps, transcript_path=transcript)
    session.send("hi")
    lines = [json.loads(l) for l in transcript.read_text().splitlines()]
    events = [r["event"] for r in lines]
    assert "session_start" in events
    assert "user" in events
    assert "assistant" in events
