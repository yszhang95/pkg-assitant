from __future__ import annotations

import os
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown

from . import loop as loop_mod
from .client import make_litellm_client, make_openai_client
from .tools import ToolDeps, cleanup_background_jobs

console = Console()


def _check_key(backend: str) -> None:
    if backend == "openai" and not os.environ.get("OPENAI_API_KEY"):
        console.print("[red]OPENAI_API_KEY not set[/red] — export it before running the agent.")
        raise typer.Exit(code=2)


def _make_session(model: str | None, backend: str, log: bool, workspace: Path) -> loop_mod.AgentSession:
    if backend == "litellm":
        client = make_litellm_client(model=model)
    else:
        client = make_openai_client(model=model)
    deps = ToolDeps(workspace=workspace)
    transcript = loop_mod.default_transcript_path(workspace) if log else None
    session = loop_mod.AgentSession(client=client, deps=deps, transcript_path=transcript)
    if transcript:
        console.print(f"[dim]transcript: {transcript}[/dim]")
    return session


def chat(
    model: str | None = typer.Option(None, "--model", "-m", help="Model name. Use provider-prefixed form for LiteLLM (e.g. anthropic/claude-sonnet-4-6)."),
    backend: str = typer.Option("openai", "--backend", "-b", help="LLM backend: openai or litellm."),
    log: bool = typer.Option(True, "--log/--no-log", help="Write a JSONL transcript to workspaces/logs/agent/."),
    workspace: Path = typer.Option(Path("workspaces"), "--workspace"),
) -> None:
    """Interactive REPL with the pkg-assistant agent."""
    _check_key(backend)
    session = _make_session(model, backend, log, workspace)
    console.print("[bold]pkg-assistant chat[/bold] — Ctrl-D or 'exit' to quit.\n")
    try:
        while True:
            try:
                user = console.input("[bold cyan]you›[/bold cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                return
            if not user:
                continue
            if user.lower() in {"exit", "quit", ":q"}:
                return
            try:
                reply = session.send(user)
            except Exception as e:
                console.print(f"[red]error:[/red] {type(e).__name__}: {e}")
                continue
            console.print()
            console.print(Markdown(reply or "_(empty response)_"))
            console.print()
    finally:
        pids = cleanup_background_jobs(session.deps)
        if pids:
            console.print(f"[dim]Terminated background job(s): {pids}[/dim]")


def ask(
    message: str = typer.Argument(..., help="One-shot user message."),
    model: str | None = typer.Option(None, "--model", "-m"),
    backend: str = typer.Option("openai", "--backend", "-b", help="LLM backend: openai or litellm."),
    log: bool = typer.Option(True, "--log/--no-log"),
    workspace: Path = typer.Option(Path("workspaces"), "--workspace"),
) -> None:
    """Send a single message, print the reply, exit."""
    _check_key(backend)
    session = _make_session(model, backend, log, workspace)
    reply = session.send(message)
    console.print(Markdown(reply or "_(empty response)_"))
