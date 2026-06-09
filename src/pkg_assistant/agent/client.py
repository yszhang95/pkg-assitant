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


def make_litellm_client(model: str | None = None, api_key: str | None = None, api_base: str | None = None) -> LLMClient:
    """LiteLLM-backed client — supports any provider via model-name prefixes.

    Model examples:
      openai/gpt-4o, anthropic/claude-sonnet-4-6, vertex_ai/gemini-pro, ...
    Provider API keys are read from the standard env vars (OPENAI_API_KEY,
    ANTHROPIC_API_KEY, etc.).  Pass api_key / api_base to override.
    """
    import litellm

    chosen = model or os.environ.get("LLM_MODEL") or os.environ.get("OPENAI_MODEL") or "claude-sonnet-4-6"
    _api_key = api_key or os.environ.get("LLM_API_KEY")
    _api_base = api_base or os.environ.get("LLM_API_BASE") or os.environ.get("OPENAI_BASE_URL")

    class _LiteLLMClient:
        def __init__(self) -> None:
            self.model = chosen

        def chat_complete(self, messages: list[dict], tools: list[dict]) -> Any:
            kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            if _api_key:
                kwargs["api_key"] = _api_key
            if _api_base:
                kwargs["api_base"] = _api_base
            return litellm.completion(**kwargs)

    return _LiteLLMClient()
