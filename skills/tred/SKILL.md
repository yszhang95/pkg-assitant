---
name: tred
description: Configure and run the TRED 3D LArTPC detector response simulator. Use when the user wants to run TRED on an HDF5 input, estimate hardware needs, or diagnose a failed run.
---

# TRED skill

This skill makes the [TRED](https://github.com/yszhang95/tred) simulator
runnable through the `pkg-assistant` engine (and any other agent that
loads schema-compliant skills).

## Inputs

HDF5 file. Each top-level group is treated as one event; the size metric
is the total number of dataset elements under that group. If the file
has no top-level groups, root datasets are bundled into a single
synthetic event.

## Command

```
uv run tred -c <config.yaml> fullsim -i <input.hdf5> -o <output.npz>
```

For test runs against a single event, the engine appends `--event <id>`.

## Outputs

NPZ file written to the path passed via `-o`.

## Resource estimation

`size_metric * 4 bytes * 8x overhead` per event; batch size capped at 4
to honour the upstream "~1 event per GPU-second to GPU-minute" target.

## Completion

A successful event emits a log line matching
`event[ _-]?<id> (done|finished|completed|processed)`.
The engine's completion checker scans logs for that pattern.

## Files

| File | Purpose |
|------|---------|
| `skill.yaml` | Manifest (schema-validated) |
| `scripts/probe_hdf5.py` | Helper: HDF5 → InputManifest JSON |
| `templates/config.yaml.j2` | Config renderer |
| `log_patterns.yaml` | Regexes for OOM, timeouts, progress, etc. |
| `retry_rules.yaml` | Deterministic retry actions per error class |

To extend, edit the YAML files. Python is only needed for `probe_hdf5.py`.
