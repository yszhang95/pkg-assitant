from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import os
import signal
import time

from pkg_assistant.core.completion.checker import check as completion_check
from pkg_assistant.core.hardware.probe import probe_hardware
from pkg_assistant.core.logs.parser import parse_log
from pkg_assistant.core.planning.retry_policy import apply_for_error_class
from pkg_assistant.core.runtime.runner import run as run_subprocess, run_background
from pkg_assistant.core.safety.validator import (
    Suggestion,
    ValidationError,
    validate_suggestion,
)
from pkg_assistant.core.utils.json_io import read_json, write_json
from pkg_assistant.core.utils.paths import runs_for
from pkg_assistant.skills import loader as skill_loader

from .catalog import CatalogEntry


# ---------------------------------------------------------------- tool impls

@dataclass
class ToolDeps:
    """Runtime dependencies a tool may need. Injected at session creation.

    ``workspace`` is the ``workspaces/`` root; per-skill paths
    (``runs/<skill>/{logs,reports,tmp,configs/generated}``) are derived at
    dispatch time via :func:`pkg_assistant.core.utils.paths.runs_for`.
    """
    workspace: Path
    background_pids: list[int] = field(default_factory=list)


def _ok(**kw: Any) -> dict:
    return {"ok": True, **kw}


def _err(msg: str, **kw: Any) -> dict:
    return {"ok": False, "error": msg, **kw}


def _clean_path(p: str) -> str:
    """Strip whitespace and stray trailing punctuation the LLM may append."""
    return p.strip().rstrip(".,;:!? \t")


def _list_skills(_: ToolDeps, _args: dict) -> dict:
    names = skill_loader.available()
    out = []
    for n in names:
        sk = skill_loader.load(n)
        out.append({"name": sk.name, "description": sk.manifest.description})
    return _ok(skills=out)


def _describe_skill(_: ToolDeps, args: dict) -> dict:
    name = args["skill"]
    try:
        sk = skill_loader.load(name)
    except KeyError as e:
        return _err(str(e))
    return _ok(
        name=sk.name,
        description=sk.manifest.description,
        package=sk.manifest.package.model_dump(),
        input_kind=sk.manifest.input.kind.value,
        command_template=sk.manifest.command.template,
        allowed_fields=sorted(sk.allowed_config_fields),
        estimation=sk.manifest.estimation.model_dump(),
        skill_md=(sk.skill_dir / "SKILL.md").read_text() if (sk.skill_dir / "SKILL.md").exists() else "",
    )


def _get_hardware(_: ToolDeps, _args: dict) -> dict:
    return _ok(hardware=probe_hardware().model_dump())


def _plan(deps: ToolDeps, args: dict) -> dict:
    name = args["skill"]
    input_path = Path(_clean_path(args["input_path"]))
    base_path = args.get("base_config_path")
    import yaml
    if base_path:
        base = yaml.safe_load(Path(base_path).read_text()) or {}
    else:
        base = {}
    try:
        sk = skill_loader.load(name)
        paths = runs_for(deps.workspace, sk.name)
        paths.ensure()
        hw = probe_hardware()
        manifest = sk.probe_inputs(input_path)
        plan = sk.estimate_resources(manifest, hw)
        # Preserve any skill-specific keys already written by recommend_config
        # (e.g. module_yaml, convo_o_shape, batch_scheme for TRED) so that
        # calling plan does not wipe a previously rendered config.
        if not base_path:
            existing = paths.configs / "config.yaml"
            if existing.exists():
                from pkg_assistant.skills.schemas import ResourcePlan
                raw = yaml.safe_load(existing.read_text()) or {}
                _plan_keys = set(ResourcePlan.model_fields.keys()) | {"runtime", "device"}
                base = {k: v for k, v in raw.items() if k not in _plan_keys}
        cfg_path = sk.render_config(plan, base, paths.configs / "config.yaml")
        expected = sk.expected_event_ids(manifest)
        write_json(paths.reports / "expected_events.json", {"expected_event_ids": expected})
        write_json(paths.reports / "resource_plan.json", {
            "skill": sk.name, "plan": plan.model_dump(),
            "expected_event_ids": expected, "config": str(cfg_path),
        })
    except Exception as e:
        return _err(f"{type(e).__name__}: {e}")
    return _ok(
        config_path=str(cfg_path),
        plan=plan.model_dump(),
        largest_event_id=manifest.largest_event.event_id,
        largest_event_size=manifest.largest_event.size_metric,
        n_events=len(manifest.events),
        expected_event_ids=expected,
    )


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def _launch(
    deps: ToolDeps,
    args: dict,
    log_name: str,
    config_path: Path,
    event_id: str | None = None,
) -> dict:
    """Launch a background job; return immediately with job metadata."""
    name = args["skill"]
    try:
        sk = skill_loader.load(name)
    except KeyError as e:
        return _err(str(e))

    input_path = Path(_clean_path(args["input_path"]))
    paths = runs_for(deps.workspace, sk.name)
    paths.ensure()
    output = Path(args.get("output_path") or paths.tmp / f"{log_name}_output.npz")
    log = Path(args.get("log_path") or paths.logs / f"{log_name}.log")
    job_file = paths.jobs / f"{log_name}-latest.json"

    cmd = sk.build_command(config_path, input_path, output)
    extra = {"skill": name, "log_name": log_name}
    if event_id:
        extra["event_id"] = event_id

    job = run_background(cmd, log_path=log, job_file=job_file, extra=extra)
    deps.background_pids.append(job.pid)

    return _ok(
        launched=True,
        job_id=job.job_id,
        pid=job.pid,
        log_path=str(log),
        job_file=str(job_file),
        event_id=event_id,
        message=(
            f"Job launched (pid={job.pid}). "
            f"Call poll_job to check progress. Log: {log}"
        ),
    )


def _test(deps: ToolDeps, args: dict) -> dict:
    name = args["skill"]
    try:
        sk = skill_loader.load(name)
    except KeyError as e:
        return _err(str(e))

    event_id = args.get("event_id")
    if not event_id:
        try:
            manifest = sk.probe_inputs(Path(_clean_path(args["input_path"])))
            event_id = manifest.largest_event.event_id
        except Exception as e:
            return _err(f"failed to probe inputs for largest event: {e}")

    config = Path(args["config_path"])
    with sk.single_event_config(config, event_id) as test_cfg:
        # Copy temp config to a stable location so it persists after the context exits.
        import shutil
        stable_cfg = config.parent / "_active_test_config.yaml"
        shutil.copy2(test_cfg, stable_cfg)

    return _launch(deps, args, log_name="test", config_path=stable_cfg, event_id=event_id)


def _run(deps: ToolDeps, args: dict) -> dict:
    config = Path(args["config_path"])
    return _launch(deps, args, log_name="run", config_path=config)


def _poll_job(deps: ToolDeps, args: dict) -> dict:
    """Check status of a background test/run job."""
    name = args["skill"]
    log_name = args.get("log_name", "test")

    try:
        sk = skill_loader.load(name)
    except KeyError as e:
        return _err(str(e))

    paths = runs_for(deps.workspace, sk.name)
    job_file = Path(args.get("job_file") or paths.jobs / f"{log_name}-latest.json")

    if not job_file.exists():
        return _err(f"no job file found at {job_file}")

    job = json.loads(job_file.read_text())
    pid = job["pid"]
    log_path = Path(job["log_path"])
    started_at = job.get("started_at", 0)
    elapsed = round(time.time() - started_at, 1)

    running = _is_running(pid)

    log_tail: list[str] = []
    if log_path.exists():
        lines = log_path.read_text(errors="replace").splitlines()
        log_tail = lines[-25:]

    result = _ok(
        job_id=job.get("job_id"),
        pid=pid,
        running=running,
        elapsed_s=elapsed,
        event_id=job.get("event_id"),
        log_path=str(log_path),
        log_tail=log_tail,
    )

    if not running:
        # Infer exit status from the last log line or file presence.
        last_lines = " ".join(log_tail[-5:]).lower()
        if "error" in last_lines or "traceback" in last_lines:
            result["finished_status"] = "failed"
        else:
            result["finished_status"] = "completed_or_killed"

    return result


def cleanup_background_jobs(deps: ToolDeps) -> list[int]:
    """Send SIGTERM to all background PIDs still running. Return terminated PIDs."""
    terminated = []
    for pid in deps.background_pids:
        try:
            os.kill(pid, signal.SIGTERM)
            terminated.append(pid)
        except (ProcessLookupError, PermissionError):
            pass  # already gone
    deps.background_pids.clear()
    return terminated


def _check(deps: ToolDeps, args: dict) -> dict:
    name = args["skill"]
    log_path = Path(args["log_path"])
    try:
        sk = skill_loader.load(name)
        paths = runs_for(deps.workspace, sk.name)
        expected_path = Path(args.get("expected_path") or paths.reports / "expected_events.json")
        expected = read_json(expected_path).get("expected_event_ids", [])
        completed = sk.completed_event_ids(log_path)
    except Exception as e:
        return _err(f"{type(e).__name__}: {e}")
    report = completion_check(expected, completed)
    return _ok(
        all_complete=report.all_complete,
        n_expected=len(expected),
        n_completed=len(completed),
        missing=report.missing[:50],
        unexpected=report.unexpected[:50],
    )


def _diagnose(deps: ToolDeps, args: dict) -> dict:
    name = args["skill"]
    log_path = Path(args["log_path"])
    try:
        sk = skill_loader.load(name)
        report = parse_log(log_path, sk.log_patterns())
        rules = sk.retry_rules()
    except Exception as e:
        return _err(f"{type(e).__name__}: {e}")
    err_class = report.first_error_class
    excerpt = [m.line for m in report.matches if m.severity == "error"][:10]
    return _ok(
        error_class=err_class,
        rule_for_error_class=rules.get(err_class) if err_class else None,
        all_retry_rules=rules,
        allowed_fields=sorted(sk.allowed_config_fields),
        error_excerpt=excerpt,
        full_log_path=str(log_path),
    )


def _apply_suggestion(deps: ToolDeps, args: dict) -> dict:
    name = args["skill"]
    config_path = Path(args["config_path"])
    edits = args.get("edits") or []
    reason = args.get("reason", "")
    confirmed = bool(args.get("confirmed", False))

    try:
        sk = skill_loader.load(name)
        suggestion = Suggestion(reason=reason, edits=edits)
        validate_suggestion(suggestion, sk.allowed_config_fields)
    except ValidationError as e:
        return _err(f"validation failed: {e}")
    except Exception as e:
        return _err(f"{type(e).__name__}: {e}")

    if not confirmed:
        return _ok(
            applied=False,
            requires_approval=True,
            preview={"reason": reason, "edits": [e.model_dump() for e in suggestion.edits], "config": str(config_path)},
            note="set confirmed=true after the user explicitly approves",
        )

    # Apply: read the existing config, mutate runtime fields, re-render via the skill template.
    import yaml
    from pkg_assistant.skills.schemas import ResourcePlan
    base = yaml.safe_load(config_path.read_text()) or {}
    # 'runtime' block is present in template-rendered configs; absent in flat
    # configs written by recommend_config.py (which uses its own yaml.dump).
    runtime = dict(base.get("runtime") or {})
    # Inherit device from existing config so "auto" never reaches the YAML —
    # TRED passes device directly to torch.device() which rejects "auto".
    existing_device = base.get("device") or (base.get("runtime") or {}).get("device")
    if existing_device and existing_device != "auto":
        runtime.setdefault("device", existing_device)

    # Preserve all non-runtime top-level keys written by recommend_config.py
    # (response_path, module_yaml, tile_yaml, noise, shapes, batch_scheme …).
    plan_keys = set(ResourcePlan.model_fields.keys()) | {"runtime", "device"}
    preserved = {k: v for k, v in base.items() if k not in plan_keys}

    # Route each edit: ResourcePlan fields update the runtime block;
    # skill-specific top-level fields (e.g. batch_scheme) update the flat
    # YAML preserved section so they reach the skill config as-is.
    for edit in suggestion.edits:
        if edit.field in ResourcePlan.model_fields:
            runtime[edit.field] = edit.value
        else:
            preserved[edit.field] = edit.value

    try:
        plan = ResourcePlan.model_validate(runtime)
    except Exception as e:
        return _err(f"invalid plan after edits: {e}")
    sk.render_config(plan, preserved, config_path)
    return _ok(applied=True, edits=[e.model_dump() for e in suggestion.edits], config_path=str(config_path))


def _recommend_config(deps: ToolDeps, args: dict) -> dict:
    """Subprocess-invoke a skill's `recommend_config.py` if it ships one.

    The skill's helper does the actual work — auto-discovery of
    geometry / response / GPU, FFT-friendly shape derivation, batch
    tuning, and event_list filtering — and writes a complete
    config.yaml. The agent's job is just to forward the user's inputs
    and surface the helper's output.

    For TRED, the helper lives at
    skills/tred/scripts/recommend_config.py.  Other skills can ship
    their own `recommend_config.py` under the same path.
    """
    import subprocess
    import sys as _sys

    name = args["skill"]
    try:
        sk = skill_loader.load(name)
    except Exception as e:
        return _err(f"{type(e).__name__}: {e}")

    helper = sk.skill_dir / "scripts" / "recommend_config.py"
    if not helper.is_file():
        return _err(
            f"skill {name!r} does not ship scripts/recommend_config.py; "
            f"use the `plan` tool instead.",
            helper_path=str(helper),
        )

    paths = runs_for(deps.workspace, sk.name)
    out_path = Path(args.get("config_path") or paths.configs / "config.yaml")
    report_path = Path(args.get("report_path") or paths.reports / "recommend.json")

    cmd: list[str] = [_sys.executable, str(helper),
                      "--in", _clean_path(args["input_path"]),
                      "--output", str(out_path),
                      "--report", str(report_path)]
    if args.get("module_yaml"):
        cmd += ["--module-yaml", str(args["module_yaml"])]
    if args.get("tile_yaml"):
        cmd += ["--tile-yaml", str(args["tile_yaml"])]
    if args.get("response"):
        cmd += ["--response", str(args["response"])]
    if args.get("gpu_bytes") is not None:
        cmd += ["--gpu-bytes", str(int(args["gpu_bytes"]))]
    for field, flag in (("uncorr_noise_e", "--uncorr-noise"),
                        ("thres_noise_e",  "--thres-noise"),
                        ("reset_noise_e",  "--reset-noise"),
                        ("threshold_e",    "--threshold")):
        if args.get(field) is not None:
            cmd += [flag, str(float(args[field]))]
    if args.get("event_list"):
        cmd += ["--event-list", ",".join(str(x) for x in args["event_list"])]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except Exception as e:
        return _err(f"recommend_config invocation failed: {e}")

    payload: dict[str, Any] = {
        "config_path": str(out_path) if out_path.exists() else None,
        "report_path": str(report_path) if report_path.exists() else None,
        "stdout_tail": "\n".join(result.stdout.splitlines()[-15:]),
        "stderr_tail": "\n".join(result.stderr.splitlines()[-25:]),
        "return_code": result.returncode,
    }

    # Parse the report and surface a compact memory_summary so the LLM
    # has concrete per-stage numbers to relay to the user. Without this,
    # the helper's analysis lives only as YAML comments + a JSON file
    # the agent never reads, and the user sees nothing about memory in
    # chat — which is what motivated this wrapper.
    if report_path.exists():
        try:
            rep = read_json(report_path)
            stages = rep.get("stage_bytes_at_peak", {}) or {}
            stage_info = rep.get("stage_info", {}) or {}
            stage_suggestions = rep.get("stage_suggestions", {}) or {}
            budget = rep.get("budget_bytes")
            mem: dict[str, Any] = {
                "peak_event_id": rep.get("peak_event_id"),
                "peak_n_active_pixels": rep.get("peak_n_active_pixels"),
                "n_events": rep.get("n_events"),
                "gpu_bytes": rep.get("gpu_bytes"),
                "gpu_source": rep.get("gpu_source"),
                "budget_bytes": budget,
                "budget_gb": (round(budget / 1024**3, 3)
                              if budget else None),
                "advisory": rep.get("advisory"),
                "stages": {},
                "auto_event_filter": rep.get("auto_event_filter"),
            }
            for stage, b in stages.items():
                info = stage_info.get(stage, {}) or {}
                entry: dict[str, Any] = {
                    "bytes": int(b),
                    "gb": round(int(b) / 1024**3, 3),
                    "description": info.get("description"),
                    "knob": info.get("knob"),
                    "tunable": info.get("tunable"),
                    "verdict": stage_suggestions.get(stage),
                }
                if budget:
                    entry["fits"] = int(b) <= int(budget)
                mem["stages"][stage] = entry
            payload["memory_summary"] = mem
        except Exception as e:
            payload["memory_summary_error"] = f"{type(e).__name__}: {e}"

    if result.returncode != 0:
        return _err("recommend_config exited non-zero; see stderr_tail",
                    **payload)
    return _ok(**payload)


# ----------------------------------------------------------- tool registry

DISPATCH: dict[str, Callable[[ToolDeps, dict], dict]] = {
    "list_skills": _list_skills,
    "describe_skill": _describe_skill,
    "get_hardware": _get_hardware,
    "plan": _plan,
    "recommend_config": _recommend_config,
    "test": _test,
    "run": _run,
    "poll_job": _poll_job,
    "check": _check,
    "diagnose": _diagnose,
    "apply_suggestion": _apply_suggestion,
}


def build_tool_specs(catalog: list[CatalogEntry]) -> list[dict]:
    """OpenAI function-calling tool definitions; skill enum baked from catalog."""
    skill_enum = [e.name for e in catalog] or ["__none__"]

    def _skill_param() -> dict:
        return {"type": "string", "enum": skill_enum, "description": "Name of the skill to operate on."}

    def fn(name: str, description: str, props: dict, required: list[str]) -> dict:
        return {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    return [
        fn("list_skills", "List all discoverable skills with their descriptions.", {}, []),
        fn("describe_skill", "Return a skill's full SKILL.md plus its allowed_fields, command template, and estimation params.",
           {"skill": _skill_param()}, ["skill"]),
        fn("get_hardware", "Probe and return the local hardware (CPUs, RAM, GPUs).", {}, []),
        fn("plan",
           "Probe the input file and hardware, estimate resources, and render a config.yaml using the engine's flat estimator. Use `recommend_config` instead when the skill ships its own recommender (e.g. tred) — the recommender does FFT-aware shape derivation, batch tuning, and event_list filtering that `plan` cannot.",
           {"skill": _skill_param(),
            "input_path": {"type": "string", "description": "Path to the package's input file."},
            "base_config_path": {"type": "string", "description": "Optional YAML to merge into the rendered config."}},
           ["skill", "input_path"]),
        fn("recommend_config",
           "Invoke the skill's own `scripts/recommend_config.py` helper to compose a complete, validated config.yaml from input + auto-discovered geometry/response/GPU + per-event memory analysis. Prefer this over `plan` for skills that ship the helper (TRED does). Returns the rendered config path, the helper's stdout/stderr tails, and a structured `memory_summary` (per-stage bytes, knob, verdict vs. GPU budget, peak event, advisory). When the result includes `memory_summary`, ALWAYS quote the per-stage numbers and the budget in your reply to the user — that's the only place those numbers surface in chat.",
           {"skill": _skill_param(),
            "input_path": {"type": "string", "description": "Path to the input HDF5."},
            "config_path": {"type": "string", "description": "Output config YAML path; defaults to workspaces/runs/<skill>/configs/generated/config.yaml."},
            "report_path": {"type": "string", "description": "Output JSON report path; defaults to workspaces/runs/<skill>/reports/recommend.json."},
            "module_yaml": {"type": "string", "description": "Detector module YAML (auto-discovered if omitted)."},
            "tile_yaml": {"type": "string", "description": "Tile-layout YAML (auto-discovered if omitted)."},
            "response": {"type": "string", "description": "Response NPZ (auto-discovered from input dir if omitted)."},
            "gpu_bytes": {"type": "integer", "description": "GPU budget in bytes; auto-detected when omitted."},
            "uncorr_noise_e": {"type": ["number", "null"], "description": "Uncorrelated noise sigma in electrons (the YAML stores it as ke-, divided by 1000). Omit or pass null if the user did not specify noise."},
            "thres_noise_e":  {"type": ["number", "null"], "description": "Threshold/discriminator noise sigma in electrons. Omit or pass null if unset."},
            "reset_noise_e":  {"type": ["number", "null"], "description": "Reset noise sigma in electrons. Omit or pass null if unset."},
            "threshold_e":    {"type": "number", "description": "Hit threshold in electrons."},
            "event_list":     {"type": "array", "items": {"type": "integer"},
                               "description": "Optional explicit event IDs to write into event_list:; otherwise the helper auto-filters by GPU budget."}},
           ["skill", "input_path"]),
        fn("test",
           "Launch a background test on a single event (largest by default). Returns immediately with pid/job_id — the process runs in the background. Always tell the user which event_id is being tested and that they can ask for status. Use poll_job to track progress.",
           {"skill": _skill_param(),
            "config_path": {"type": "string"},
            "input_path": {"type": "string"},
            "event_id": {"type": "string", "description": "Specific event to test; omit to use the largest event."}},
           ["skill", "config_path", "input_path"]),
        fn("run",
           "Launch the full job in the background. Returns immediately with pid/job_id. Use poll_job to track progress.",
           {"skill": _skill_param(),
            "config_path": {"type": "string"},
            "input_path": {"type": "string"}},
           ["skill", "config_path", "input_path"]),
        fn("poll_job",
           "Check the status of a running or recently finished background job. Returns: running (bool), elapsed_s, event_id, last 25 log lines, finished_status (if done). Call this whenever the user asks for progress, status, or whether the job is done.",
           {"skill": _skill_param(),
            "log_name": {"type": "string", "enum": ["test", "run"], "description": "Which job to poll — 'test' or 'run'. Default: 'test'."},
            "job_file": {"type": "string", "description": "Path to job JSON; omit to use the latest test/run job."}},
           ["skill"]),
        fn("check",
           "Compare expected vs completed event IDs from a run log.",
           {"skill": _skill_param(),
            "log_path": {"type": "string"},
            "expected_path": {"type": "string", "description": "Path to expected_events.json; defaults to workspaces/runs/<skill>/reports/expected_events.json."}},
           ["skill", "log_path"]),
        fn("diagnose",
           "Parse a log to extract error class, excerpts, and the retry rules + allowed fields for the skill. Use this to inform a fix proposal — do NOT call this to apply a fix.",
           {"skill": _skill_param(),
            "log_path": {"type": "string"}},
           ["skill", "log_path"]),
        fn("apply_suggestion",
           "Apply field edits to a config. Always call first with confirmed=false to preview; only set confirmed=true after the user explicitly approves the edits.",
           {"skill": _skill_param(),
            "config_path": {"type": "string"},
            "reason": {"type": "string"},
            "edits": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "field": {"type": "string", "description": "Must be in the skill's allowed_fields."},
                        "value": {},
                    },
                    "required": ["field", "value"],
                    "additionalProperties": False,
                },
            },
            "confirmed": {"type": "boolean", "default": False}},
           ["skill", "config_path", "edits"]),
    ]


def dispatch(name: str, args: dict, deps: ToolDeps) -> dict:
    impl = DISPATCH.get(name)
    if impl is None:
        return _err(f"unknown tool: {name}")
    try:
        return impl(deps, args)
    except Exception as e:
        return _err(f"{type(e).__name__}: {e}")


def to_tool_message(content: dict) -> str:
    """Serialize a tool result to the string OpenAI expects in tool messages."""
    return json.dumps(content, default=str)
