#!/usr/bin/env python3
"""TRED input probe.

Reads an HDF5 file, emits an InputManifest JSON to --out:

    {"input_path": "...", "events": [{"event_id": "...", "size_metric": N, "extra": {}}], "extra": {}}

Convention: each top-level group in the HDF5 file is one event, sized by
the total number of dataset elements under that group. If the file has
no top-level groups, root datasets are bundled as a single 'root' event.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py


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


def probe(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"input not found: {path}")

    events: list[dict] = []
    extra: dict = {}

    with h5py.File(path, "r") as f:
        groups = [k for k, v in f.items() if isinstance(v, h5py.Group)]
        root_datasets = [k for k, v in f.items() if isinstance(v, h5py.Dataset)]

        if groups:
            for key in groups:
                size = _walk_event_size(f[key])
                events.append({"event_id": key, "size_metric": float(size), "extra": {"kind": "group"}})
        elif root_datasets:
            total = sum(_dataset_size(f[k]) for k in root_datasets)
            events.append({
                "event_id": "root",
                "size_metric": float(total),
                "extra": {"kind": "root", "datasets": root_datasets},
            })

        extra["root_attrs"] = {k: str(v) for k, v in f.attrs.items()}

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
