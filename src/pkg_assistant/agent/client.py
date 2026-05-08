from __future__ import annotations

import os
from typing import Any, Protocol


class LLMClient(Protocol):
    """The minimal surface the loop needs. Lets us inject fakes in tests."""

    def chat_complete(self, messages: list[dict], tools: list[dict]) -> Any:
        ...


def make_openai_client(model: str | None = None, api_key: str | None = None, base_url: str | None = None) -> LLMClient:
    from openai import OpenAI

    raw = OpenAI(
        api_key=api_key or os.environ.get("OPENAI_API_KEY"),
        base_url=base_url or os.environ.get("OPENAI_BASE_URL"),
    )
    chosen = model or os.environ.get("OPENAI_MODEL") or "gpt-5.4-nano"

    class _OpenAIClient:
        def __init__(self) -> None:
            self.model = chosen
            self._raw = raw

        def chat_complete(self, messages: list[dict], tools: list[dict]) -> Any:
            return self._raw.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools or None,
                tool_choice="auto" if tools else "none",
            )

    return _OpenAIClient()
