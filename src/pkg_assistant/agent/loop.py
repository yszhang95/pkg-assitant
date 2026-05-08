from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from . import catalog as catalog_mod
from . import prompt as prompt_mod
from . import tools as tools_mod
from .client import LLMClient

MAX_TOOL_ROUNDS = 12  # safety stop on runaway loops


class AgentSession:
    """Stateful chat session: messages + tool catalog + transcript log."""

    def __init__(
        self,
        client: LLMClient,
        deps: tools_mod.ToolDeps,
        catalog: list[catalog_mod.CatalogEntry] | None = None,
        transcript_path: Path | None = None,
    ):
        self.client = client
        self.deps = deps
        self.catalog = catalog if catalog is not None else catalog_mod.build()
        self.tools = tools_mod.build_tool_specs(self.catalog)
        self.system_prompt = prompt_mod.build_system_prompt(self.catalog)
        self.messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        self.transcript_path = transcript_path
        if transcript_path is not None:
            transcript_path.parent.mkdir(parents=True, exist_ok=True)
            self._log({"event": "session_start", "ts": time.time(),
                       "system_prompt": self.system_prompt,
                       "tool_count": len(self.tools)})

    def _log(self, record: dict[str, Any]) -> None:
        if self.transcript_path is None:
            return
        with self.transcript_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")

    def send(self, user_message: str) -> str:
        """Send one user turn; return the final assistant text."""
        self.messages.append({"role": "user", "content": user_message})
        self._log({"event": "user", "ts": time.time(), "content": user_message})

        for round_idx in range(MAX_TOOL_ROUNDS):
            response = self.client.chat_complete(self.messages, self.tools)
            choice = response.choices[0]
            msg = choice.message

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
            }
            tool_calls = getattr(msg, "tool_calls", None) or []
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in tool_calls
                ]
            self.messages.append(assistant_msg)
            self._log({"event": "assistant", "ts": time.time(),
                       "content": msg.content,
                       "tool_calls": assistant_msg.get("tool_calls", []),
                       "round": round_idx})

            if not tool_calls:
                return msg.content or ""

            for tc in tool_calls:
                args: dict | None = None
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    result = {"ok": False, "error": f"invalid JSON args: {e}"}
                else:
                    result = tools_mod.dispatch(tc.function.name, args, self.deps)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tools_mod.to_tool_message(result),
                })
                self._log({"event": "tool_result", "ts": time.time(),
                           "tool": tc.function.name, "args": args if isinstance(args, dict) else None,
                           "result": result, "round": round_idx})

        # Fell off the loop — too many tool rounds.
        msg = "(stopped: exceeded tool-call rounds)"
        self.messages.append({"role": "assistant", "content": msg})
        self._log({"event": "assistant_fallback", "ts": time.time(), "content": msg})
        return msg


def default_transcript_path(workspace: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return workspace / "logs/agent" / f"session-{stamp}.jsonl"
