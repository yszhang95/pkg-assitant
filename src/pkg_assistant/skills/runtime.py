from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from pkg_assistant.core.hardware.schemas import HardwareInfo
from pkg_assistant.core.logs.parser import parse_log
from pkg_assistant.core.planning.estimator import baseline_plan

from .manifest import CompletionSource, SkillManifest
from .schemas import InputManifest, LogPattern, ResourcePlan


class Skill:
    """A loaded skill: manifest + resolved skill directory.

    Provides the same surface the old PackageAdapter offered, but everything
    is driven from the manifest + sidecar files + optional helper scripts.
    Subprocesses run with sys.executable so helpers see the same venv.
    """

    def __init__(self, manifest: SkillManifest, skill_dir: Path):
        self.manifest = manifest
        self.skill_dir = skill_dir
        self._jinja = Environment(
            loader=FileSystemLoader(skill_dir),
            undefined=StrictUndefined,
            keep_trailing_newline=True,
        )

    @property
    def name(self) -> str:
        return self.manifest.name

    @property
    def allowed_config_fields(self) -> set[str]:
        return set(self.manifest.config.allowed_fields)

    # ---------------- input ----------------
    def probe_inputs(self, path: Path) -> InputManifest:
        helper = self.manifest.input.helper
        if helper is None:
            raise NotImplementedError(
                f"skill {self.name!r} declares input.kind={self.manifest.input.kind} "
                "but no built-in probe exists; declare an input.helper script."
            )
        helper_path = (self.skill_dir / helper).resolve()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            out_path = Path(tmp.name)
        try:
            subprocess.run(
                [sys.executable, str(helper_path), "--in", str(path), "--out", str(out_path)],
                check=True,
            )
            data = json.loads(out_path.read_text())
        finally:
            out_path.unlink(missing_ok=True)
        return InputManifest.model_validate(data)

    def expected_event_ids(self, manifest: InputManifest) -> list[str]:
        return manifest.event_ids

    # ---------------- planning ----------------
    def estimate_resources(
        self, manifest: InputManifest, hw: HardwareInfo
    ) -> ResourcePlan:
        est = self.manifest.estimation
        largest = manifest.largest_event
        per_event_bytes = int(
            largest.size_metric * est.feature_dim * est.bytes_per_value * est.overhead_factor
        )
        plan = baseline_plan(manifest, hw, per_event_bytes)
        if est.max_batch_size is not None:
            plan.batch_size = min(plan.batch_size, est.max_batch_size)
        plan.batch_size = max(plan.batch_size, est.min_batch_size)
        return plan

    # ---------------- config ----------------
    def render_config(
        self, plan: ResourcePlan, base: dict[str, Any], out_path: Path
    ) -> Path:
        tpl = self._jinja.get_template(self.manifest.config.template)
        rendered = tpl.render(plan=plan.model_dump(), base=base or {})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered)
        return out_path

    # ---------------- runtime ----------------
    def build_command(
        self,
        config_path: Path,
        input_path: Path,
        output_path: Path,
        event_id: str | None = None,
    ) -> list[str]:
        ctx = {
            "config": str(config_path),
            "input": str(input_path),
            "output": str(output_path),
            "event_id": event_id or "",
        }
        cmd = [tok.format(**ctx) for tok in self.manifest.command.template]
        if event_id is not None and self.manifest.command.event_flag:
            cmd.extend(tok.format(**ctx) for tok in self.manifest.command.event_flag)
        return cmd

    # ---------------- logs ----------------
    def log_patterns(self) -> list[LogPattern]:
        path = self.skill_dir / self.manifest.log_patterns_file
        raw = yaml.safe_load(path.read_text()) or []
        return [LogPattern(**p) for p in raw]

    def completed_event_ids(self, log_path: Path) -> list[str]:
        spec = self.manifest.completion
        if spec.source is CompletionSource.HELPER:
            assert spec.helper is not None
            helper_path = (self.skill_dir / spec.helper).resolve()
            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
                out = Path(tmp.name)
            try:
                subprocess.run(
                    [sys.executable, str(helper_path), "--log", str(log_path), "--out", str(out)],
                    check=True,
                )
                data = json.loads(out.read_text())
            finally:
                out.unlink(missing_ok=True)
            return list(data.get("completed_event_ids", []))

        # log_pattern source: scan once, dedupe, preserve order
        report = parse_log(log_path, self.log_patterns())
        ids: list[str] = []
        seen: set[str] = set()
        for m in report.matches:
            if m.pattern_name != spec.pattern_name:
                continue
            eid = m.captures.get("event_id")
            if eid and eid not in seen:
                ids.append(eid)
                seen.add(eid)
        return ids

    # ---------------- retry ----------------
    def retry_rules(self) -> dict[str, Any]:
        path = self.skill_dir / self.manifest.retry_rules_file
        return yaml.safe_load(path.read_text()) or {}
