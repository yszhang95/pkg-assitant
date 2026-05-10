#!/usr/bin/env python3
"""TRED input probe.

Reads an HDF5 file and emits an InputManifest JSON to --out:

    {"input_path": "...",
     "events": [{"event_id": "...", "size_metric": N, "extra": {...}}, ...],
     "extra": {...}}

Behavior is schema-aware:

1. NDLAr "steps" schema (the file has a top-level dataset named
   ``segments`` containing a structured array). Each row is one Geant4
   step; the row's ``event_id`` field identifies the parent event. We
   group rows by ``event_id`` and emit one EventDescriptor per unique id,
   with ``size_metric`` = number of rows for that event.

   The column name ``event_id`` and the role of ``segments`` are taken
   directly from upstream: see ``tred.loaders.steps_from_ndh5`` in
   ``src/tred/loaders.py`` (search for ``_dkeys['int32'] = ['event_id', ...]``)
   and ``tred.plots.graph_effq.make_nd`` (which calls
   ``StepLoader(h5py.File(input_path), transform=steps_from_ndh5)``).
   We don't import ``tred.loaders`` directly because it pulls in
   ``torch``, which is not in pkg_assistant's engine venv. The fallback
   below uses the same upstream fields, so any future rename to
   ``segments[event_id]`` upstream MUST be mirrored here.

2. Top-level groups (legacy fallback): each top-level h5py.Group is one
   event, sized by the total dataset element count under it.

3. Otherwise: bundle root datasets into one synthetic ``root`` event.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np


SEGMENTS_DATASET = "segments"
EVENT_ID_FIELD = "event_id"   # cf. tred/loaders.py: _dkeys['int32'][0]


def _dataset_size(node: h5py.Dataset) -> int:
    return int(node.size)


def _walk_event_size(group: h5py.Group) -> int:
    total = 0
    for _, item in group.items():
        if isinstance(item, h5py.Dataset):
            total += _dataset_size(item)
        elif isinstance(item, h5py.Group):
            total += _walk_event_size(item)
    return total


def _probe_steps_schema(seg: h5py.Dataset) -> tuple[list[dict], dict]:
    if EVENT_ID_FIELD not in (seg.dtype.names or ()):
        raise ValueError(
            f"'{SEGMENTS_DATASET}' lacks '{EVENT_ID_FIELD}' field; "
            f"upstream tred.loaders may have changed schema. "
            f"Available fields: {seg.dtype.names}"
        )
    ids = np.asarray(seg[EVENT_ID_FIELD][:])
    unique, counts = np.unique(ids, return_counts=True)
    events = [
        {
            "event_id": str(int(eid)),
            "size_metric": float(int(c)),
            "extra": {"schema": "steps", "n_segments": int(c)},
        }
        for eid, c in zip(unique.tolist(), counts.tolist())
    ]
    extra = {
        "schema": "steps",
        "segments_dataset": SEGMENTS_DATASET,
        "n_segments_total": int(seg.shape[0]),
        "n_events": int(unique.size),
        "fields": list(seg.dtype.names or ()),
    }
    return events, extra


def probe(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"input not found: {path}")

    events: list[dict] = []
    extra: dict = {}

    with h5py.File(path, "r") as f:
        if SEGMENTS_DATASET in f and isinstance(f[SEGMENTS_DATASET], h5py.Dataset):
            events, extra = _probe_steps_schema(f[SEGMENTS_DATASET])
        else:
            groups = [k for k, v in f.items() if isinstance(v, h5py.Group)]
            root_datasets = [k for k, v in f.items() if isinstance(v, h5py.Dataset)]
            if groups:
                for key in groups:
                    size = _walk_event_size(f[key])
                    events.append({
                        "event_id": key,
                        "size_metric": float(size),
                        "extra": {"schema": "group", "kind": "group"},
                    })
                extra["schema"] = "group"
            elif root_datasets:
                total = sum(_dataset_size(f[k]) for k in root_datasets)
                events.append({
                    "event_id": "root",
                    "size_metric": float(total),
                    "extra": {"schema": "root", "kind": "root", "datasets": root_datasets},
                })
                extra["schema"] = "root"

        extra["root_attrs"] = {k: str(v) for k, v in f.attrs.items()}
        extra["root_keys"] = list(f.keys())

    return {"input_path": str(path), "events": events, "extra": extra}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in", dest="input", required=True, type=Path)
    p.add_argument("--out", dest="output", required=True, type=Path)
    args = p.parse_args(argv)
    manifest = probe(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
