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
│   │   ├── planning/    estimator, retry_policy
│   │   ├── runtime/     subprocess runner
│   │   ├── logs/        regex parser
│   │   ├── completion/  expected vs completed event diffing
│   │   ├── safety/      validator (field-edit allow-list enforcement)
│   │   └── utils/       json_io, paths
│   ├── skills/                                 # the engine's skill machinery
│   │   ├── manifest.py                         # SkillManifest pydantic model
│   │   ├── schemas.py                          # InputManifest, ResourcePlan, ...
│   │   ├── loader.py                           # discover skills/<name>/
│   │   ├── runtime.py                          # Skill class (no per-package code)
│   │   └── _schema_export.py                   # regenerate skill_schema.json
│   ├── agent/                                  # LLM-driven conversational agent
│   │   ├── catalog.py                          # discovers skills + reads SKILL.md frontmatter
│   │   ├── prompt.py                           # builds the system prompt from the catalog
│   │   ├── tools.py                            # tool definitions + dispatch (list_skills, plan,
│   │   │                                       #   execute, diagnose, apply_suggestion, …)
│   │   ├── loop.py                             # AgentSession: stateful message loop, tool rounds,
│   │   │                                       #   JSONL transcript logging
│   │   ├── client.py                           # LLMClient protocol + OpenAI adapter + LiteLLM adapter
│   │   │                                       #   openai: OPENAI_API_KEY / OPENAI_MODEL / OPENAI_BASE_URL
│   │   │                                       #   litellm: LLM_MODEL / LLM_API_KEY / LLM_API_BASE (provider keys auto-read)
│   │   └── chat_cli.py                         # `chat` (REPL) and `ask` (one-shot) CLI commands
│   └── llm/                                    # provider abstraction stubs
│       └── providers/
│
├── skills/                                     # the actual Skills
│   └── tred/                                   # FIRST skill
│       ├── SKILL.md
│       ├── skill.yaml                          # validated against agent_interface/skill_schema.json
│       ├── scripts/
│       │   ├── probe_hdf5.py                   # HDF5 -> InputManifest JSON
│       │   ├── estimate_memory.py              # memory estimation helper
│       │   ├── recommend_config.py             # config recommendation helper
│       │   └── validate_shapes.py              # shape validation helper
│       ├── templates/config.yaml.j2
│       ├── log_patterns.yaml
│       └── retry_rules.yaml
│
├── agent_interface/skill_schema.json           # canonical JSON Schema (regenerated from pydantic)
├── prompts/                                    # LLM prompt stubs (reserved for future use)
├── workspaces/                                 # gitignored, per-skill runtime tree
│   ├── packages/<skill>/                       # upstream package source (e.g. TRED checkout)
│   ├── data/<skill>/                           # input data (recommended location)
│   ├── runs/<skill>/                           # logs, reports, tmp, configs/generated
│   └── logs/agent/                             # JSONL chat-session transcripts
└── tests/{core,skills,agent,llm}/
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
  `skill.yaml -> config.allowed_fields`. `core/safety/validator.py`
  (`validate_suggestion`) rejects edits to any other field.
- **All LLM actions** flow through: schema validation → `validate_suggestion`
  → (Phase 4 pending: user approval UI) → apply.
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
pkg-assistant chat      [--model <m>] [--backend openai|litellm] [--workspace <path>]   # interactive LLM REPL
pkg-assistant ask <msg> [--model <m>] [--backend openai|litellm] [--workspace <path>]   # one-shot LLM query
```

Two backends are supported (default: `openai`):

| Backend | Flag | Env vars | Default model |
|---------|------|----------|---------------|
| `openai` | `--backend openai` | `OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL` | `gpt-4o` |
| `litellm` | `--backend litellm` | `LLM_MODEL` (or `OPENAI_MODEL`), `LLM_API_KEY`, `LLM_API_BASE`; provider keys (e.g. `ANTHROPIC_API_KEY`) are picked up automatically | `claude-sonnet-4-6` |

With LiteLLM, prefix the model name with the provider to target non-OpenAI endpoints:
`anthropic/claude-sonnet-4-6`, `vertex_ai/gemini-pro`, `openai/gpt-4o`, etc.

## Development phases

| Phase | Scope | Status |
|-------|-------|--------|
| 1 | Deterministic core + Skill format + TRED skill (probe, estimator, generator, runner, log parser, completion checker) | complete |
| 2 | `retry_rules.yaml` consumer + retry policy executor (`core/planning/retry_policy.py`) | complete |
| 3 | LLM agent layer: OpenAI tool-use loop, `chat`/`ask` CLI, JSONL transcripts | complete |
| 4 | Safety layer: field-edit allow-list validator (`core/safety/validator.py`); workspace path enforcer + approval UI | partial (validator done; enforcer/approvals pending) |
| 5 | Skill packaging polish: SKILL.md activation hints, tool_manifest.json | not started |
| 6 | Optional FastAPI layer + dashboard | not started |

Current phase: **4 (in progress)**.
