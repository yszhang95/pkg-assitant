---
name: tred
description: Configure and run the TRED 3D LArTPC detector response simulator. Use when the user wants to run TRED on an HDF5 input, estimate hardware needs, tune chunksum/convo shapes, or diagnose a failed run. **Read the "Rules for LLMs" section below first; do not improvise.**
---

# TRED skill

This skill makes the [TRED](https://github.com/yszhang95/tred) simulator
runnable through the `pkg-assistant` engine (and any other agent that
loads schema-compliant skills).

## Rules for LLMs

These apply when the user asks to **set up, configure, or run TRED**.
Outside that scope (general questions, debugging, code review) ignore
this section.

1. **Use the provided scripts. Do not improvise with other tools.**
   The skill ships four scripts under `skills/tred/scripts/`:
   `recommend_config.py`, `estimate_memory.py`, `validate_shapes.py`,
   `probe_hdf5.py`. Every config decision goes through one of these.
   Do not call `nvidia-smi`, `h5py`, `find`, `ls`, `python -c "import
   numpy"`, or any other tool to gather information the recommender
   already discovers — it auto-detects GPU, geometry, response, and
   per-event memory internally and prints what it found.
2. **Run the recommender first, exactly once.** Pass `--in <hdf5>` and
   the noise levels (`--uncorr-noise <e->`, `--thres-noise <e->`,
   `--reset-noise <e->`). Override paths only if the recommender errors
   asking for disambiguation. Do not pre-probe the input or pre-search
   for response files.
3. **The run command is the one the recommender prints on stderr.**
   Copy it verbatim. Do not add `--event-id`, `--event`, `-n`, or any
   other flag — TRED's `fullsim` does not accept event-filtering flags.
   Event filtering is via the `event_list:` key inside the YAML, which
   the recommender populates automatically to skip events that exceed
   the GPU budget.
4. **Trust error messages and act on them.** When the recommender
   errors (missing NPZ keys, ambiguous response files, invalid shape),
   the message contains the exact next command. Do not re-construct
   files from scratch (e.g. don't re-`np.savez` a response NPZ guessing
   `npath=10` if the error provides a one-shot fix).
5. **Do not generate config.yaml content yourself.** Even if the
   recommender's output looks "wrong" or "needs tweaks", consult the
   per-stage analysis section in the YAML header before changing
   values. Hand-typed configs from training-data memory routinely use
   wrong field names (`uncorrelated_noise` vs `uncorr_noise`), wrong
   units (electron-volts vs ke⁻), or shapes that violate
   `_validate_shapes`.

If you find yourself reaching for a tool not in the script list,
**stop**: the recommender almost certainly already does what you're
about to do.

## Quickstart (an LLM should follow this exactly)

Two commands. The first generates a complete, validated config; the
second runs TRED with it. **No other flags should be invented.** Event
filtering is handled inside the YAML via `event_list:`, automatically
populated by the recommender to skip events that exceed the GPU
budget. There is **no `--event` / `--event-id` / `-n` flag on
`tred fullsim`** — do not add one.

```bash
# 1. Generate config. The recommender auto-discovers:
#      * GPU memory  (pynvml → nvidia-smi → torch)
#      * geometry YAMLs (walks up from --in looking for tests/nd_geometry/,
#        nd_geometry/, or tests/playground/; falls back to the skill's
#        bundled checkout)
#      * response NPZ  (in --in's parent directory)
#    Pass --module-yaml / --tile-yaml / --response / --gpu-bytes to override.
.venv/bin/python skills/tred/scripts/recommend_config.py \
    --in <INPUT.hdf5> \
    --uncorr-noise <E-> --thres-noise <E-> --reset-noise <E-> \
    --output workspaces/runs/tred/configs/generated/config.yaml

# 2. Run TRED. The exact command (with all paths filled in) is also
#    printed on stderr by step 1.
uv run --project workspaces/packages/tred tred \
    -c workspaces/runs/tred/configs/generated/config.yaml \
    fullsim \
    -i <INPUT.hdf5> \
    -o workspaces/runs/tred/output.npz
```

**That's it.** Do NOT probe the HDF5 separately, hunt for response
files, or check GPU with nvidia-smi — the recommender does all of that
internally and prints exactly what it found. **Do NOT pass
`--event-id` / `--event` / any other flag to `tred fullsim`** —
event filtering is via `event_list:` in the YAML, populated
automatically by the recommender to skip events that exceed the GPU
budget.

`recommend_config.py` prints the run command on stderr (with the user's
paths filled in) so an LLM that just reads the helper's output can
copy-paste.

### Filtering events when the GPU is too small

The recommender does this automatically. For each event in the input
HDF5 it computes the `chunksum_readout` peak (which is the only stage
that can't be tuned via `allowed_fields`); any event whose peak
exceeds the budget is excluded from `event_list:` in the rendered
YAML. The header reports the count and the cutoff `N_active`. To
override the auto-filter pass `--event-list 1000,1001,...` to the
recommender (writes the IDs verbatim) or set `event_list:` in the
`--config` overlay (passed through unchanged). Do NOT pass a CLI flag
to `tred fullsim` — none exists.

### Where the response NPZ comes from

The response is a per-pixel-pitch impulse-response stored as `.npz`
next to the input data, with keys `npath`, `time_tick`,
`drift_length`, `bin_size`, `response`. If you only have a `.npy` raw
array, the recommender's error includes a one-shot conversion command
that infers the missing scalar metadata from the filename
(`response_..._distance_<X>cm_binsize_<Y>cm_tick<T>us.npy`).

## Where TRED lives

This repo ships a TRED git checkout at `workspaces/packages/tred/`
(managed by `uv` — its own `pyproject.toml` lives there). The
`skill.yaml -> command.template` runs TRED via
`uv run --project workspaces/packages/tred tred …`, which on first
invocation auto-creates the per-package venv at
`workspaces/packages/tred/.venv/` and installs torch / h5py / etc.

If you have TRED installed somewhere else (a different worktree, a
global pip install), edit `skill.yaml -> command.template` to point at
it — or strip the `--project ...` arguments to fall back to whatever
`uv run tred` resolves to via `PATH`.

The bundled checkout is also where `recommend_config.py` reads
`tred.io_nd.simple_geo_parser`'s logic (mirrored, with citation) and
where the helpers cite line numbers in `graph_effq.py`.

## Inputs — NDLAr "steps" HDF5 schema

`scripts/probe_hdf5.py` recognises the NDLAr step format produced by
edep-sim → convert2h5: a top-level `segments` dataset whose rows are
Geant4 steps. Each unique value of `segments['event_id']` is one event;
`size_metric` is that event's row count.

The `event_id` field name is taken from `tred.loaders.steps_from_ndh5`
(see `_dkeys['int32']`). The probe deliberately does **not** import
`tred.loaders` — that module pulls in `torch`, which is not installed in
pkg-assistant's engine venv. Instead it reads the same dataset and
column directly via `h5py`/`numpy`. **If upstream renames `event_id` or
the `segments` dataset, mirror the change in `scripts/probe_hdf5.py`.**

If the file has no `segments` dataset, the probe falls back to:
- top-level groups (one event per group), then
- root datasets bundled into a single synthetic `root` event.

## Command

```
uv run tred -c <config.yaml> fullsim -i <input.hdf5> -o <output.npz>
```

For test runs against a single event, the engine appends `--event <id>`
(note: upstream `tred fullsim` does not currently accept `--event`; the
flag is reserved for a future TRED change. For now, set `event_list:
[<id>]` in the base config to scope a test).

## Outputs

NPZ file written to the path passed via `-o`.

## Configurable knobs (allowed_fields)

The skill explicitly exposes a **subset** of TRED's parameters. Anything
NOT in this subset is left to TRED's own defaults at runtime — the
skill template does not shadow them.

**Engine-level (only `device` survives in allowed_fields):**
TRED reads `device` at top-level. All other engine knobs
(`batch_size`, `num_workers`, `gpu_memory_ratio`, `timeout_s`,
`cache_size`, `precision`) are NOT in `allowed_fields` and are not
written into the rendered YAML — TRED never reads them, and exposing
them as suggestable would mislead the LLM into proposing edits that
have no effect. Engine state lives in
`workspaces/runs/<skill>/reports/resource_plan.json`.

**TRED top-level fields (user-tuned via `--base-config base.yaml`):**

| Field | What it sets | Source line |
|---|---|---|
| `convo_o_shape` | LacedConvo output shape | `graph_effq.py:716` |
| `chunksum_i_shape` | post-convo chunksum input shape | `graph_effq.py:724` |
| `chunksum_readout_shape` | readout chunksum shape | `graph_effq.py:723` |
| `twindow_max` | output time window in ticks | `graph_effq.py:725` |
| `npixpersuper` | pixels per supercell | `graph_effq.py:721` |
| `ntickperslice` | ticks per chunk_shape time axis | `graph_effq.py:722` |
| `batch_scheme` | `[raster_chunk, convo_chunk]` | `graph_effq.py:718` |
| `module_yaml` | detector module geometry path | `graph_effq.py:701` |
| `tile_yaml` | tile-layout geometry path | `graph_effq.py:700` |
| `response_path` | response NPZ path | `graph_effq.py:702` |

The template only renders keys the user provides in their base config
plus the top-level `device:`. Any omitted key falls through to TRED's
own value at runtime — see the `TRED_*` literals in
`scripts/estimate_memory.py` for the upstream values, cited line by
line.

### Constraints

Enforced upstream by `tred.plots.graph_effq._validate_shapes`:

- `chunksum_i_shape[i]` divides `chunk_shape[i]` (chunk_shape =
  `(npixpersuper*nimperpix, npixpersuper*nimperpix, ntickperslice)`).
- `chunksum_i_shape[i]` divides `convo_o_shape[i]`.
- `twindow_max % chunksum_readout_shape[-1] == 0`.

Enforced at runtime by `tred.convo.interlaced_symm_v2` (linear-conv, no wrap):

- `convo_o_shape[i] >= dft_shape(signal//lacing, response//lacing)[i]`
  = `(npixpersuper + response.shape[i]//lacing[i] - 1)` per axis. The
  recommender derives this exactly. The earlier
  `convo_o_shape[i] % lacing[i] == 0` constraint was removed upstream
  (it was never required by the math).

`scripts/validate_shapes.py` runs the same checks offline:

```
python skills/tred/scripts/validate_shapes.py \
    --config workspaces/runs/tred/configs/generated/config.yaml \
    --response /path/to/response.npz   # optional but recommended
```

Exit 0 = pass. Exit 1 with a list of violations on fail. The script
mirrors upstream's logic; **keep it in sync if upstream's checks
change**.

**`nimperpix` caveat:** at runtime `tred.plots.graph_effq.fullsim`
reads `nimperpix` from the response NPZ (`int(fres['npath'])`), not
from the YAML. The validator can't know that value without help, so it
falls back to the upstream module-level default of 10. Pass
`--nimperpix N` or `--response <npz>` for an accurate check; otherwise
treat shape violations involving the spatial axes (axis 0/1) as
conditional on `nimperpix=10`. With the upstream module-level defaults
(`convo_o_shape=[4,4,2048]`, `nimperpix=10`), the validator correctly
flags `4 % 10 != 0` — production usage must either widen
`convo_o_shape` to `[40, 40, 2048]` (or another multiple of 10) or run
with a response NPZ whose `npath` divides 4.

## One-shot config recommender (primary entrypoint)

`scripts/recommend_config.py` is the tool a user (or LLM) runs to get a
**complete, validated** `config.yaml` ready for `uv run tred -c <yaml>
fullsim ...`. It does the reasoning that's easy to get wrong: noise
units, FFT-friendly convo shapes, divisibility, batch-scheme tuning to
the GPU budget. **Do not hand-pick shapes** — let this tool derive them.

```
python skills/tred/scripts/recommend_config.py \
    --in <input.hdf5> \
    --module-yaml <module.yaml> \
    --tile-yaml   <tile.yaml> \
    --response    <response.npz> \
    --gpu-bytes   <N> \
    [--uncorr-noise <e->] [--thres-noise <e->] [--reset-noise <e->] \
    [--threshold <e->] [--device cuda|cpu] \
    [--config <user_overrides.yaml>] \
    [--output config.yaml] [--report report.json]
```

What it derives:

| Knob | How |
|---|---|
| `convo_o_shape` | per-lane FFT target `(npixpersuper + response.shape//lacing - 1)` per axis (linear-convo bound), rounded up to the cuFFT-cost-optimal 5-smooth integer. The lacing-divisibility constraint was removed upstream, so the recommender now picks the genuinely cheapest size. |
| `chunksum_i_shape` | `gcd(chunk_shape, convo_o_shape)` per axis — always satisfies the divisibility constraints. |
| `chunksum_readout_shape` | TRED's literal default `(1, 1, 120)` (no per-event signal). |
| `batch_scheme[0]` | Largest value such that `effq` / `chunksum_q` (∝ b₀) fits in `0.85·gpu_bytes`. |
| `batch_scheme[1]` | Smallest value such that `convo` (∝ ⌈N_active / b₁⌉) fits. Capped at `N_active` (above which `nbatch_convo = 1`). |
| `chunksum_readout` | **No knob.** If it overruns at the worst event, the recommender emits an `ADVISORY:` header line saying so — the only fix is a bigger GPU or upstream event splitting. `twindow_max` is *not* reduced (it must cover the full physics window). |

What it copies through verbatim: `module_yaml`, `tile_yaml`,
`response_path`, the user's `--config` overrides.

### Noise units (CLI vs YAML)

The CLI takes noise sigmas in **electrons** (the user's natural unit)
and writes the YAML in **ke⁻** (the unit TRED's noise model consumes).
500 e⁻ on the CLI → `uncorr_noise: 0.5` in the YAML. Field names match
TRED's `config.get(...)` keys exactly: `uncorr_noise`, `thres_noise`,
`reset_noise` (NOT `uncorrelated_noise`, NOT `discriminator_noise`).
`threshold` stays in e⁻ (per `graph_effq.py:706`).

### Response file requirement

The recommender requires a `.npz` containing the keys TRED's
`fullsim` reads at `graph_effq.py:738-747`: `npath`, `time_tick`,
`drift_length`, `bin_size`, `response`. A raw `.npy` array is rejected
with a one-line conversion command in the error message; do not
silently feed `.npy` because `fullsim` itself raises `ValueError` on
that path.

### Drilldowns

When you need to investigate a specific event (rather than compose a
full config), use the sub-routines directly:

- `estimate_memory.py` — per-event peak per (TPC, outer-batch); JSON
  with `events`, `summary`, `assumptions`, `suggested_config`.
- `validate_shapes.py` — verify a hand-edited config still passes
  `tred._validate_shapes` with optional `--nimperpix` / `--response`.
- `probe_hdf5.py` — list events in an NDLAr-steps HDF5.

## Resource estimation

The skill ships **two** estimators with different fidelity:

### Coarse (engine-level, automatic)

`size_metric * 4 bytes * 8x overhead` per event; batch size capped at 4
to honour the upstream "~1 event per GPU-second to GPU-minute" target.
This is what `pkg-assistant plan` uses when sizing batch_size against
GPU VRAM.

### Stage-aware preflight (`scripts/estimate_memory.py`)

Models the five tensors that drive TRED's GPU peak:

| Stage | Tensor | dtype | Formula |
|---|---|---|---|
| effq | qblock from raster (`graph_effq.py:397`) | float64 | `nimpsuper^(vdim-1) · n_t_effq · prod(npoints) · batch_scheme[0] · 8 B` |
| chunksum_q | signal block after ChunkSum (`:408`) | float64 | `nimpsuper^(vdim-1) · ntickperslice · prod(npoints) · batch_scheme[0] · 8 B` |
| convo | LacedConvo iblock (`:434`) | float32 | `⌈N_active/batch_scheme[1]⌉ · prod(convo_o_shape) · 4 B` |
| chunksum_i | chunksum_inplace_v2 output (`:443`) | float32 | `N_active · prod(chunksum_i_shape) · 4 B` |
| chunksum_readout | concatenated currents (`:499-500`) | float32 | `(N_active + response.shape[0]) · ceil(response.shape[1]/nimperpix) · twindow_max · 4 B` |

Where:
- `nimpsuper = npixpersuper · nimperpix` (= `chunk_shape[0:2]` at `graph_effq.py:235`).
- `vdim = 3` (transverse + drift-time voxel).
- `k = 3` is the diffusion sigma extent (3-σ envelope, empirical).
- `n_t_effq = N_T_STEP_MAX + 2·k·SIGMA_DL_TICKS` is the effq DL (drift/time) box size, set by step extent + longitudinal diffusion. Defaults: `N_T_STEP_MAX = 50` ticks (≈5 mm step at 1.6 mm/µs, 0.05 µs ticks); `SIGMA_DL_TICKS = 10` ticks. → `n_t_effq = 110` ticks. This replaces the previous use of `ntickperslice = 32` for the effq DL axis (a ~3.4× correction). `ntickperslice` is still the DL extent **after** ChunkSum and so still drives `chunksum_q`.
- `batch_scheme[0]` (default `100`, `graph_effq.py:718`) is the raster-chunk size that drives effq / chunksum_q memory; it is **not** the engine's `ResourcePlan.batch_size` — that field is no longer rendered into the YAML at all (TRED never read it).
- `batch_scheme[1]` (default `50`) sets the convo iteration chunk; bigger values give fewer convo iterations and lower convo memory.
- `N_active` = peak unique pixel count across the **(TPC, outer-batch)** tuples processed by the inner loop, NOT the event-wide total. `chunksum_readout(currents)` is called once per (TPC, outer-batch) at `graph_effq.py:499`; its buffer is freed before the next call, so GPU peak is the worst single call. Within each TPC we voxel-set-dedupe the (y, z) endpoints and split into outer batches of `4096*8 = 32768` segments (`graph_effq.py:245` hard-coded), then take the max across all (TPC, batch) tuples. Mirrors `concatenate_waveforms`' `torch.unique(location[:, :-1], dim=0)` at `graph_effq.py:145-146`.
- `response.shape` comes from the response NPZ (`fres["response"].shape`); when absent, defaults to `(nimperpix·9, nimperpix·9, 6400)`.

Run:

```
python skills/tred/scripts/estimate_memory.py \
    --in <input.hdf5> \
    --out <report.json> \
    --module-yaml <module.yaml> \
    --tile-yaml <tile.yaml> \
    [--config <rendered_config.yaml>] \
    [--response <response.npz>] \
    [--gpu-bytes N] \
    [--event-id ID]
```

`--module-yaml` and `--tile-yaml` are required (no playground defaults
— upstream geometry construction depends on which detector you're
running). Reference YAMLs that ship in TRED's repo
(both `old_geo=True`):

| Detector | module YAML | tile YAML |
|---|---|---|
| 2x2 | `tests/playground/2x2_mod2mod_variation.yaml` | `tests/playground/multi_tile_layout-2.4.16.yaml` |
| ND-LAr complex | `tests/nd_geometry/ndlar-module.yaml` | `tests/nd_geometry/multi_tile_layout-3.0.40.yaml` |

### Pixel-counting note

`N_active` is the size of the deduplicated set of pixel cells touched
by segment endpoints within each TPC, summed across hit TPCs. This is
much tighter than the bounding-box `(Δy/pitch+1)·(Δz/pitch+1)` we
tried first — that overestimated by 100–1000× for line-like multi-TPC
events (long muons, neutrino showers crossing many modules) because
endpoints at opposite TPC corners gave the BB the full TPC face.

The voxel-set count itself is still an **upper bound** on what TRED
actually allocates at runtime: post-drift diffusion can shift pixels
slightly and post-convolution sparsification can drop cells with
sub-threshold charge. Treat the report's `n_active_pixels` as a
realistic worst case, not a runtime ground truth.

### Output schema

Each event produces a `stage_bytes` map, a `peak_bytes`/`peak_stage`
pair, a `fits_in_gpu` boolean (when `--gpu-bytes` is given), and a
`recommendations: []` list. Each recommendation has the shape
`{action, field, suggested_value, rationale}` where `field` is one of
the names in `config.allowed_fields` so the agent can pass it directly
to `apply_suggestion`. The summary block reports `max_peak_bytes`,
`max_peak_event_id`, `by_stage_max`, and `n_events_overrun`.

### Recommendation strategy by `peak_stage`

`effq`, `chunksum_q`, `convo`, and `chunksum_i` scale with knobs the
agent can edit; `chunksum_readout` does not.

- `effq` / `chunksum_q` (∝ `batch_scheme[0]`) → `set batch_scheme = [⌊budget / per_unit_bytes⌋, batch_scheme[1]]`.
- `convo` (∝ ⌈N_active / batch_scheme[1]⌉ · prod(convo_o_shape)) → `set batch_scheme = [batch_scheme[0], <larger b1>]` so `nbatch_convo` drops below the budget.
- `chunksum_i` → halve the time axis of `chunksum_i_shape` (must remain a divisor of `chunk_shape[2]=ntickperslice` and `convo_o_shape[2]`; verify with `validate_shapes.py`).
- `chunksum_readout` → **advisory only**. None of the allowed_fields reduces this stage: `twindow_max` must cover the physics time window (cutting it loses late-arriving signals), and no other allowed_field appears in the formula. The advisory surfaces the diagnosis so the agent escalates (bigger GPU, upstream event split) instead of tweaking config.

### `suggested_config` block

Every report ends with a `suggested_config` block: the YAML keys the
user (or agent) should add to their base config, combining:

1. The geometry / response paths the user passed via CLI
   (`--module-yaml`, `--tile-yaml`, `--response`) — so a single helper
   invocation captures everything needed to re-run.
2. Any keys carried through from `--config`.
3. `batch_scheme` (always emitted so the user sees what was used —
   either their override or TRED's upstream default `[100, 50]`).
4. Memory-driven recommendations from the per-event analysis.

The agent can copy `suggested_config` verbatim into a base.yaml or
feed each entry into `apply_suggestion`. Keys not listed are left to
TRED's own defaults.

The 0.85 GPU-usable fraction is hard-coded in the helper to match
`core/planning/estimator.py`'s `1 - VRAM_HEADROOM` constant (0.85).
The estimator does NOT auto-apply edits — it only reports them. The
engine's flat estimator continues to drive `pkg-assistant plan`'s
batch-size selection; the stage-aware report is the source of truth
when there's a disagreement.

### `nimperpix` caveat

`nimperpix` is normally read from the response NPZ at runtime
(`int(fres["npath"])`, `graph_effq.py:745`). The estimator falls back
to the upstream module-level default of 10 when the NPZ isn't
provided. Pass `--response <npz>` for an accurate check; otherwise the
report's `assumptions.response_present` is `false` and a warning is
emitted.

## Completion

A successful event emits a log line matching
`event[ _-]?<id> (done|finished|completed|processed)`.
The engine's completion checker scans logs for that pattern.

## Failure handling

| Error class | Source | Auto-retry |
|---|---|---|
| `cuda_oom` | torch OOM | **no** — surfaces to agent; fix is reduce `batch_scheme` |
| `cpu_memory` | python MemoryError | rule mutates engine plan only — TRED ignores `num_workers`, so this is a no-op for TRED |
| `timeout` | runner | rule mutates engine plan only — runner currently doesn't pass `timeout_s` to subprocess, so this is a no-op |
| `cuda_error` | runtime CUDA failure | yes — fall back to `device=cpu` |
| `shape_mismatch` | `_validate_shapes` ValueError | **no** — see below |

`cuda_oom` has no auto-retry because TRED's GPU memory is controlled by
`batch_scheme: [raster_chunk, convo_chunk]`, which is a list and can't be
targeted by index with the generic `scale`/`set` ops. The agent should
diagnose which stage is over budget (effq/chunksum_q → reduce
`batch_scheme[0]`; convo → increase `batch_scheme[1]`) and propose a
concrete replacement list via `apply_suggestion`.

`shape_mismatch` is intentionally listed with an empty action list — the
fix is axis-specific divisibility tuning that generic `scale`/`set` rules
can't express. The LLM diagnose tool surfaces the class, the regex
captures (axis, offending value, reference value), and the relevant
`allowed_fields` so the agent can propose a concrete patch the user
applies by hand.

## Files

| File | Purpose |
|------|---------|
| `skill.yaml` | Manifest (schema-validated) |
| `templates/config.yaml.j2` | Config renderer (top-level shapes + runtime block) |
| `scripts/probe_hdf5.py` | Helper: HDF5 → InputManifest JSON, segments-aware |
| `scripts/validate_shapes.py` | Offline shape-constraint checker |
| `scripts/estimate_memory.py` | Stage-aware memory estimator (5 stages, per-event report) |
| `scripts/recommend_config.py` | **One-shot config composer** — given input + geometry + response + GPU + noise, emits a complete fullsim config |
| `log_patterns.yaml` | Regexes for OOM, timeouts, shape errors, progress |
| `retry_rules.yaml` | Deterministic retry actions per error class |

## Skill-development rule (project-wide)

**When you write helper scripts inside `skills/<pkg>/`, reuse `<pkg>`'s
own loaders / validators / parsers wherever possible** — direct import
when the engine venv supports it, mirror-with-citation when it doesn't.
Re-deriving upstream's logic silently drifts when upstream changes
(rename a column, tighten a constraint), so the skill keeps reporting
stale numbers while the real run fails. See the citations in
`probe_hdf5.py` (`tred.loaders.steps_from_ndh5`) and
`validate_shapes.py` (`tred.plots.graph_effq._validate_shapes`) for
worked examples.

For worked examples, see the citation headers in
`scripts/probe_hdf5.py` (`tred.loaders.steps_from_ndh5` column
convention), `scripts/validate_shapes.py`
(`tred.plots.graph_effq._validate_shapes`), and
`scripts/estimate_memory.py` (`tred.io_nd.simple_geo_parser` mirror,
`tred.plots.graph_effq` module-level defaults, and the per-stage
tensor citations).

To extend, edit the YAML files. Python is only needed for the helper
scripts.
