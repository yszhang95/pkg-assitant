# AGENTS.md — pkg-assistant

This file defines the architecture, safety rules, and contracts for any
agent (Codex, Claude Code, or custom) working in this repository.

## Architecture

A generic core engine + a directory of **schema-validated Skills**, one
per supported package. The engine never holds package-specific code;
everything that varies per package lives in a Skill.

```
pkg-assistant
├── src/pkg_assistant/
│   ├── cli.py, main.py                         # entry points
│   ├── core/                                   # package-agnostic engine
│   │   ├── hardware/    probe + schemas
│   │   ├── planning/    estimator, resource_plan
│   │   ├── runtime/     subprocess runner
│   │   ├── logs/        regex parser
│   │   ├── completion/  expected vs completed event diffing
│   │   ├── safety/      (Phase 4) workspace, validator, approvals
│   │   └── utils/       json/yaml IO
│   ├── skills/                                 # the engine's skill machinery
│   │   ├── manifest.py                         # SkillManifest pydantic model
│   │   ├── schemas.py                          # InputManifest, ResourcePlan, ...
│   │   ├── loader.py                           # discover skills/<name>/
│   │   ├── runtime.py                          # Skill class (no per-package code)
│   │   └── _schema_export.py                   # regenerate skill_schema.json
│   └── llm/                                    # (Phase 3) provider abstraction
│
├── skills/                                     # the actual Skills
│   └── tred/                                   # FIRST skill
│       ├── SKILL.md
│       ├── skill.yaml                          # validated against agent_interface/skill_schema.json
│       ├── scripts/probe_hdf5.py               # helper: HDF5 -> InputManifest JSON
│       ├── templates/config.yaml.j2
│       ├── log_patterns.yaml
│       └── retry_rules.yaml
│
├── agent_interface/skill_schema.json           # canonical JSON Schema (regenerated from pydantic)
├── prompts/                                    # (Phase 3) LLM prompts
├── workspaces/                                 # gitignored, per-skill runtime tree
│   ├── packages/<skill>/                       # upstream package source (e.g. TRED checkout)
│   ├── data/<skill>/                           # input data (recommended location)
│   ├── runs/<skill>/                           # logs, reports, tmp, configs/generated
│   └── logs/agent/                             # global chat-session transcripts
└── tests/{core,skills}/
```

## Adding a package = adding a Skill

To support a new package, create `skills/<name>/` with:

| File | Required? | Purpose |
|------|-----------|---------|
| `skill.yaml` | yes | manifest, validated against `agent_interface/skill_schema.json` |
| `SKILL.md` | yes | human/agent-readable summary (frontmatter activation conditions) |
| `templates/config.yaml.j2` | yes | Jinja2 template; receives `plan` and `base` |
| `log_patterns.yaml` | yes | list of `LogPattern` dicts |
| `retry_rules.yaml` | yes | error_class -> list of retry actions |
| `scripts/<helper>.py` | as declared in manifest | input probes, completion extractors |

Most logic is declarative. Helper scripts are only used when the
manifest declares them (e.g. for non-trivial input parsing).

### Manifest schema (canonical: `agent_interface/skill_schema.json`)

The pydantic model in `src/pkg_assistant/skills/manifest.py` is the
source of truth. To regenerate the JSON Schema artifact:

```bash
python -m pkg_assistant.skills._schema_export
```

A test guards against drift between the model and the artifact.

### Helper script contract

Helpers run as subprocesses with the engine's Python interpreter and
must accept `--in <path>` and `--out <path>` and emit JSON conforming to
the documented shape:

- Input probe: `InputManifest` (`{input_path, events: [{event_id, size_metric, extra}], extra}`)
- Completion extractor: `{"completed_event_ids": [...]}`

## Skill discovery

`skills/loader.py` searches:

1. Paths in `PKG_ASSISTANT_SKILL_PATH` (colon-separated), if set
2. `<repo_root>/skills/`

A directory is a skill iff it contains a valid `skill.yaml`.

## Safety rules

- **LLM must NEVER** run shell commands, touch the filesystem, generate
  executable Python, or write paths outside `workspaces/`.
- **Allowed fields for LLM-suggested edits** are declared per skill in
  `skill.yaml -> config.allowed_fields`. The action validator
  (Phase 4) rejects edits to any other field.
- **All LLM actions** flow through: schema validation → action validator
  → user approval → apply.
- **Workspace restriction:** the runner never writes outside
  `workspaces/runs/<skill>/`.
- **Retry order:** deterministic `retry_rules.yaml` is consulted first;
  the LLM is invoked only when no rule matches.

## Workflow

```
SCAN_HARDWARE → PROBE_INPUTS → SELECT_LARGEST → BUILD_EXPECTED →
  ESTIMATE_RESOURCES → RENDER_CONFIG → TEST_LARGEST →
  (success → RUN_FULL) | (fail → PARSE_LOG → RULE_RETRY?
                                  → LLM_ANALYSIS → APPROVAL → APPLY → RETEST)
RUN_FULL → PARSE_LOG → COMPARE_IDS → (complete → DONE)
                                   | (missing → DIAGNOSE → APPROVAL → SAFE_RERUN)
```

## CLI commands

```bash
pkg-assistant skills                         # list discovered skills
pkg-assistant hardware                       # print probed hardware
pkg-assistant plan      --skill <name> --input <path>
pkg-assistant test      --skill <name> --config <cfg.yaml> --input <path>
pkg-assistant run       --skill <name> --config <cfg.yaml> --input <path>
pkg-assistant check     --skill <name> --log <log>
```

## Development phases

| Phase | Scope |
|-------|-------|
| 1 | Deterministic core + Skill format + TRED skill (probe, estimator, generator, runner, log parser, completion checker) |
| 2 | `retry_rules.yaml` consumer + retry policy executor |
| 3 | LLM failure analyzer (OpenAI gpt-5.4-nano default), structured JSON output |
| 4 | Safety layer: action validation, approval flow, `workspaces/` enforcement |
| 5 | Skill packaging polish: SKILL.md activation hints, tool_manifest.json |
| 6 | Optional FastAPI layer + dashboard |

Current phase: **1 (complete; skill-based architecture)**.
