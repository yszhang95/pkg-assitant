from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from pkg_assistant.core.completion.checker import check
from pkg_assistant.core.hardware.probe import probe_hardware
from pkg_assistant.core.runtime.runner import run as run_subprocess
from pkg_assistant.core.utils.json_io import read_json, write_json
from pkg_assistant.core.utils.paths import runs_for
from pkg_assistant.skills import loader as skill_loader
from pkg_assistant.skills.runtime import Skill
from pkg_assistant.agent.chat_cli import ask as _ask_cmd, chat as _chat_cmd

app = typer.Typer(
    no_args_is_help=True,
    help="pkg-assistant: deterministic-first runtime for scientific Python packages",
)
console = Console()

DEFAULT_SKILL = "tred"
DEFAULT_WORKSPACE = Path("workspaces")


def _skill(name: str) -> Skill:
    try:
        return skill_loader.load(name)
    except KeyError as e:
        raise typer.BadParameter(str(e))


@app.command()
def skills() -> None:
    """List discoverable skills."""
    for name in skill_loader.available():
        console.print(f"- {name}")


@app.command()
def hardware() -> None:
    """Print detected hardware."""
    hw = probe_hardware()
    table = Table(title="Hardware")
    table.add_column("Field")
    table.add_column("Value")
    table.add_row("CPU (logical)", str(hw.cpu_count_logical))
    table.add_row("CPU (physical)", str(hw.cpu_count_physical))
    table.add_row("RAM total (GB)", f"{hw.ram_total_gb:.1f}")
    table.add_row("RAM available (GB)", f"{hw.ram_available_gb:.1f}")
    table.add_row("GPUs", str(len(hw.gpus)))
    for g in hw.gpus:
        table.add_row(f"  GPU {g.index}", f"{g.name} — {g.total_memory_gb:.1f} GB")
    console.print(table)


@app.command()
def plan(
    input: Path = typer.Option(..., "--input", "-i", exists=True, dir_okay=False),
    skill: str = typer.Option(DEFAULT_SKILL, "--skill", "-s"),
    workspace: Path = typer.Option(DEFAULT_WORKSPACE, "--workspace"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Override resource_plan.json output path."),
    config_out: Path | None = typer.Option(None, "--config-out", help="Override generated config path."),
    base_config: Path | None = typer.Option(None, "--base-config", help="YAML to merge into the rendered config"),
) -> None:
    """Probe input + hardware, estimate resources, render a config."""
    sk = _skill(skill)
    paths = runs_for(workspace, sk.name)
    paths.ensure()
    out = out or paths.reports / "resource_plan.json"
    config_out = config_out or paths.configs / "config.yaml"

    hw = probe_hardware()
    manifest = sk.probe_inputs(input)
    resource_plan = sk.estimate_resources(manifest, hw)

    base: dict = {}
    if base_config is not None:
        import yaml
        base = yaml.safe_load(base_config.read_text()) or {}

    cfg_path = sk.render_config(resource_plan, base, config_out)
    expected_ids = sk.expected_event_ids(manifest)

    write_json(out, {
        "skill": sk.name,
        "input": str(input),
        "config": str(cfg_path),
        "hardware": hw.model_dump(),
        "plan": resource_plan.model_dump(),
        "expected_event_ids": expected_ids,
    })
    write_json(paths.reports / "expected_events.json", {"expected_event_ids": expected_ids})
    console.print(f"[green]Plan written:[/green] {out}")
    console.print(f"[green]Config rendered:[/green] {cfg_path}")
    console.print(f"[green]Largest event:[/green] {manifest.largest_event.event_id} (size={manifest.largest_event.size_metric:.0f})")


@app.command()
def test(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False),
    input: Path = typer.Option(..., "--input", "-i", exists=True, dir_okay=False),
    skill: str = typer.Option(DEFAULT_SKILL, "--skill", "-s"),
    workspace: Path = typer.Option(DEFAULT_WORKSPACE, "--workspace"),
    output: Path | None = typer.Option(None, "--output", "-o"),
    log: Path | None = typer.Option(None, "--log"),
    event_id: str | None = typer.Option(None, "--event-id"),
) -> None:
    """Run the package on a single (largest by default) event."""
    sk = _skill(skill)
    paths = runs_for(workspace, sk.name)
    paths.ensure()
    output = output or paths.tmp / "test_output.npz"
    log = log or paths.logs / "test.log"

    manifest = sk.probe_inputs(input)
    eid = event_id or manifest.largest_event.event_id
    with sk.single_event_config(config, eid) as test_cfg:
        cmd = sk.build_command(test_cfg, input, output)
        console.print(f"[cyan]Test command:[/cyan] {' '.join(cmd)}")
        console.print(f"[cyan]Test event:[/cyan] {eid} (via event_list in temp config)")
        result = run_subprocess(cmd, log_path=log)
    if result.success:
        console.print(f"[green]Test passed[/green] in {result.duration_s:.1f}s; log: {result.log_path}")
    else:
        console.print(f"[red]Test failed[/red] (rc={result.return_code}); log: {result.log_path}")
        raise typer.Exit(code=result.return_code)


@app.command()
def run(
    config: Path = typer.Option(..., "--config", "-c", exists=True, dir_okay=False),
    input: Path = typer.Option(..., "--input", "-i", exists=True, dir_okay=False),
    skill: str = typer.Option(DEFAULT_SKILL, "--skill", "-s"),
    workspace: Path = typer.Option(DEFAULT_WORKSPACE, "--workspace"),
    output: Path | None = typer.Option(None, "--output", "-o"),
    log: Path | None = typer.Option(None, "--log"),
) -> None:
    """Run the full job."""
    sk = _skill(skill)
    paths = runs_for(workspace, sk.name)
    paths.ensure()
    output = output or paths.tmp / "run_output.npz"
    log = log or paths.logs / "run.log"

    cmd = sk.build_command(config, input, output)
    console.print(f"[cyan]Run command:[/cyan] {' '.join(cmd)}")
    result = run_subprocess(cmd, log_path=log)
    if not result.success:
        console.print(f"[red]Run failed[/red] (rc={result.return_code}); log: {result.log_path}")
        raise typer.Exit(code=result.return_code)
    console.print(f"[green]Run finished[/green] in {result.duration_s:.1f}s; log: {result.log_path}")


@app.command(name="check")
def check_cmd(
    log: Path = typer.Option(..., "--log", exists=True, dir_okay=False),
    skill: str = typer.Option(DEFAULT_SKILL, "--skill", "-s"),
    workspace: Path = typer.Option(DEFAULT_WORKSPACE, "--workspace"),
    expected: Path | None = typer.Option(None, "--expected"),
    out: Path | None = typer.Option(None, "--out"),
) -> None:
    """Compare expected vs completed event IDs from a log."""
    sk = _skill(skill)
    paths = runs_for(workspace, sk.name)
    paths.ensure()
    expected = expected or paths.reports / "expected_events.json"
    out = out or paths.reports / "missing_events.json"

    expected_ids = read_json(expected)["expected_event_ids"]
    completed_ids = sk.completed_event_ids(log)
    report = check(expected_ids, completed_ids)
    write_json(out, report.model_dump())
    write_json(paths.reports / "completed_events.json", {"completed_event_ids": completed_ids})
    if report.all_complete:
        console.print(f"[green]All {len(report.expected)} events completed.[/green]")
    else:
        head = report.missing[:10]
        more = "..." if len(report.missing) > 10 else ""
        console.print(f"[yellow]Missing {len(report.missing)}/{len(report.expected)} events:[/yellow] {head}{more}")
        raise typer.Exit(code=1)


app.command(name="chat")(_chat_cmd)
app.command(name="ask")(_ask_cmd)


if __name__ == "__main__":
    app()
