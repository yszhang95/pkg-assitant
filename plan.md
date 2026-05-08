# Deterministic Resource Agent — Full Implementation Plan

## Goal

Build a deterministic Python-based resource configuration and execution agent that:

1. Detects local hardware resources.
2. Parses structured input jobs/events.
3. Selects the largest event.
4. Estimates required resources.
5. Generates runtime configuration files.
6. Tests the largest event first.
7. Parses structured logs.
8. Applies deterministic retry rules.
9. Uses LLM only for unknown failure diagnosis and reconfiguration suggestions.
10. Requires explicit user approval before applying LLM-generated changes.
11. Runs the full workload after validation.
12. Verifies completed event IDs against expected event IDs.
13. Diagnoses incomplete jobs and proposes safe reruns.

The architecture must be:
- deterministic-first
- LLM-assisted
- agent-compatible
- Codex-compatible
- Claude Code-compatible
- reusable by custom agents
- upgradeable into Skills

---

# Core Architecture Principles

## Golden Rule

Python is the source of truth.

LLM is only:
- natural language interface
- unknown failure analyzer
- suggestion generator

LLM must NEVER:
- execute shell commands
- directly modify files
- bypass safety validation
- decide unsafe resource allocations
- write outside workspace/

---

# High-Level Workflow

text SCAN_HARDWARE     ↓ PARSE_INPUT     ↓ SELECT_LARGEST_EVENT     ↓ BUILD_EXPECTED_EVENT_LIST     ↓ ESTIMATE_RESOURCES     ↓ GENERATE_CONFIG     ↓ TEST_LARGEST_EVENT     ↓ TEST_SUCCESS?     ├── YES → RUN_FULL_JOB     └── NO             ↓         PARSE_LOG             ↓         RULE_RETRY_AVAILABLE?             ├── YES → APPLY_RULE_RETRY             └── NO                     ↓                 LLM_ANALYSIS                     ↓                 USER_APPROVAL                     ↓                 APPLY_SAFE_ACTIONS                     ↓                 RETEST  RUN_FULL_JOB     ↓ PARSE_FINAL_LOG     ↓ COMPARE_EXPECTED_IDS     ↓ ALL_COMPLETE?     ├── YES → FINISH     └── NO             ↓         ANALYZE_MISSING_EVENTS             ↓         LLM_OPTIONAL_DIAGNOSIS             ↓         USER_APPROVAL             ↓         SAFE_RERUN 

---

# Project Structure

text resource-agent/ │ ├── AGENTS.md ├── README.md ├── pyproject.toml ├── .gitignore │ ├── skills/ │   └── resource-agent/ │       ├── SKILL.md │       ├── references/ │       │   ├── architecture.md │       │   ├── workflow.md │       │   └── safety.md │       └── scripts/ │           └── run_resource_agent.py │ ├── agent_interface/ │   ├── tool_manifest.json │   ├── input_schema.json │   ├── output_schema.json │   ├── action_schema.json │   └── log_schema.json │ ├── data/ │   └── sample_input.json │ ├── rules/ │   ├── resource_rules.yaml │   ├── retry_rules.yaml │   ├── log_patterns.yaml │   └── software_profiles.yaml │ ├── prompts/ │   ├── failure_diagnosis.md │   └── reconfig_suggestion.md │ ├── configs/ │   ├── base.yaml │   └── generated/ │       └── config.yaml │ ├── workspace/ │   ├── logs/ │   │   ├── test.log │   │   └── run.log │   │ │   ├── reports/ │   │   ├── expected_events.json │   │   ├── completed_events.json │   │   ├── missing_events.json │   │   ├── resource_plan.json │   │   └── llm_suggestion.json │   │ │   └── tmp/ │ ├── src/ │   └── resource_agent/ │ │       ├── main.py │       ├── cli.py │       ├── state_machine.py │ │       ├── hardware/ │       │   ├── probe.py │       │   └── schemas.py │ │       ├── input/ │       │   ├── parser.py │       │   ├── event_selector.py │       │   ├── expected_events.py │       │   └── schemas.py │ │       ├── planning/ │       │   ├── estimator.py │       │   ├── resource_plan.py │       │   ├── retry_policy.py │       │   └── schemas.py │ │       ├── config/ │       │   ├── generator.py │       │   ├── validator.py │       │   └── templates/ │       │       └── default.yaml.j2 │ │       ├── runtime/ │       │   ├── test_runner.py │       │   ├── job_runner.py │       │   ├── monitor.py │       │   └── completion_checker.py │ │       ├── logs/ │       │   ├── parser.py │       │   ├── patterns.py │       │   └── classifiers.py │ │       ├── llm/ │       │   ├── ollama_client.py │       │   ├── intent_parser.py │       │   └── failure_analyzer.py │ │       ├── safety/ │       │   ├── workspace.py │       │   ├── action_validator.py │       │   ├── approvals.py │       │   └── allowed_fields.py │ │       └── utils/ │           ├── json_io.py │           ├── yaml_io.py │           └── hashing.py │ └── tests/     ├── test_probe.py     ├── test_parser.py     ├── test_selector.py     ├── test_estimator.py     ├── test_generator.py     ├── test_retry_policy.py     ├── test_log_parser.py     ├── test_completion_checker.py     └── test_safety.py 

---

# Technology Stack

## Core

- Python 3.12+
- pydantic
- typer
- rich
- jinja2
- PyYAML
- pytest

## Hardware

- pynvml
- psutil

## Optional LLM

- Ollama
- qwen2.5:7b
- mistral
- llama3

## APIs

- FastAPI (optional)

---

# CLI Commands

## Plan

bash python -m resource_agent.main plan \   --input data/input.json \   --out workspace/reports/resource_plan.json 

## Test Largest Event

bash python -m resource_agent.main test \   --config configs/generated/config.yaml \   --event-id E123 \   --log workspace/logs/test.log 

## Diagnose Failure

bash python -m resource_agent.main diagnose \   --log workspace/logs/test.log \   --out workspace/reports/llm_suggestion.json 

## Apply Approved Actions

bash python -m resource_agent.main apply \   --config configs/generated/config.yaml \   --suggestion workspace/reports/llm_suggestion.json 

## Run Full Job

bash python -m resource_agent.main run \   --config configs/generated/config.yaml \   --log workspace/logs/run.log 

## Check Completion

bash python -m resource_agent.main check \   --expected workspace/reports/expected_events.json \   --log workspace/logs/run.log 

---

# Resource Estimation Strategy

## Inputs

Resource estimation must consider:

- event size
- feature dimension
- sequence length
- image dimensions
- batch size
- concurrency
- software profile
- model profile
- VRAM
- RAM
- CPU cores

## Estimation Formula

python estimated_memory =     event_size     * feature_dim     * bytes_per_value     * overhead_factor 

## Safety Margin

Always reserve:

- 10-20% VRAM headroom
- 15-25% RAM headroom

---

# Retry Strategy

## Deterministic Retry First

Use retry_rules.yaml before LLM.

Examples:

yaml cuda_oom:   - reduce_batch_size: 0.5  cpu_memory:   - reduce_workers: 0.5  timeout:   - increase_timeout: 2.0 

## LLM Retry Only for Unknown Failures

LLM receives:
- structured logs
- current config
- hardware summary

LLM returns ONLY structured JSON.

Example:

json {   "reason": "GPU memory fragmentation",   "confidence": 0.82,   "actions": [     {       "op": "reduce",       "field": "batch_size",       "factor": 0.5     }   ],   "requires_approval": true } 

---

# Safety Model

## LLM Restrictions

LLM must NEVER:
- run shell commands
- access filesystem directly
- generate executable Python
- write arbitrary paths

## Allowed Actions

Only these fields may be changed:

- batch_size
- precision
- num_workers
- gpu_memory_ratio
- timeout
- cache_size

## Workspace Restriction

All writes must stay inside:

text workspace/ configs/generated/ 

## Validation Layer

All actions must pass:

text JSON schema validation     ↓ action_validator.py     ↓ user approval     ↓ apply 

---

# Structured Log Parsing

## Use Regex/Parser

Formatted logs must be parsed with Python regex.

DO NOT use LLM for structured logs.

## Example

python OOM_RE = re.compile(     r"CUDA out of memory.*?allocate (?P<alloc>\d+\.?\d*) GiB" ) 

## LLM Only for Unknown Logs

LLM should only analyze:
- unknown errors
- ambiguous failures
- unclassified logs

---

# Completion Verification

## Expected Events

Generated before execution:

json {   "expected_event_ids": [     "E1",     "E2",     "E3"   ] } 

## Completed Events

Extracted from logs:

json {   "completed_event_ids": [     "E1",     "E2"   ] } 

## Missing Detection

python missing =     expected_ids - completed_ids 

If missing events exist:
- parse failure logs
- diagnose
- propose safe rerun

---

# AGENTS.md Requirements

The repository must include AGENTS.md.

Codex reads AGENTS.md before work. (OpenAI Developers)

AGENTS.md should define:
- architecture
- safety rules
- workflow
- important commands
- repository structure

---

# Skills Compatibility

The repository must support:
- Codex Skills
- Claude Code Skills
- custom local agents

SKILL.md is the shared portable capability format across tools. (OpenAI Developers)

The skill must:
- describe workflow
- define activation conditions
- include references
- include optional scripts

---

# API Compatibility

Optional FastAPI layer:

text POST /plan POST /test POST /diagnose POST /apply POST /run POST /check 

This allows:
- local GUI
- custom agent integration
- web dashboard
- external orchestrators

---

# Development Phases

## Phase 1 — Deterministic Core

Implement:
- hardware probe
- input parser
- event selector
- estimator
- config generator
- test runner
- log parser
- completion checker

NO LLM YET.

## Phase 2 — Retry Rules

Implement:
- retry_rules.yaml
- retry_policy.py

Still no LLM.

## Phase 3 — LLM Failure Diagnosis

Add:
- ollama_client.py
- failure_analyzer.py
- JSON-only outputs

## Phase 4 — Safety Layer

Add:
- action validation
- approval flow
- workspace restrictions

## Phase 5 — Skill Packaging

Add:
- AGENTS.md
- SKILL.md
- tool_manifest.json

## Phase 6 — API + GUI

Optional:
- FastAPI
- web dashboard
- monitoring UI

---

# Final Design Philosophy

This system is:

text deterministic-first LLM-assisted human-approved structured-log-driven agent-compatible skill-compatible portable safe extensible 

The final architecture is:

text Python controls execution. Rules control retries. Logs control decisions. LLM assists diagnosis. Humans approve changes. 
