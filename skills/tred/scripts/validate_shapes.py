#!/usr/bin/env python3
"""TRED chunksum / convo shape validator.

Re-implements the constraint checks performed by
``tred.plots.graph_effq._validate_shapes`` (see
``workspaces/packages/tred/src/tred/plots/graph_effq.py`` lines ~78-101).

The canonical implementation lives upstream and is the source of truth.
We duplicate the checks here because the upstream module imports
``torch``, which is not in pkg_assistant's engine venv. The constraints
are short and the check is pure-Python — copy-and-cite is safer than
reimplementing on the fly. If the upstream rules grow, mirror the
changes here.

CLI:

    validate_shapes.py --config <config.yaml>
        Reads convo_o_shape, chunksum_i_shape, chunksum_readout_shape,
        twindow_max, npixpersuper, ntickperslice (and optional nimperpix,
        defaults to 10) from the YAML, derives chunk_shape and lacing
        the same way upstream's runit() does, then runs the checks.
        Exit 0 on pass, exit 1 with a structured JSON error on fail.

    validate_shapes.py --in <something> --out <path.json>
        Helper-protocol form: writes ``{"ok": bool, "errors": [...]}``
        to --out so the engine (or a wrapper) can consume the result
        programmatically. ``--in`` is treated as the config path.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml


# Upstream defaults — keep in sync with
# tred.plots.graph_effq module-level globals.
DEFAULT_CONVO_O_SHAPE = (4, 4, 2048)
DEFAULT_CHUNKSUM_I_SHAPE = (4, 4, 32)
DEFAULT_CHUNKSUM_READOUT_SHAPE = (1, 1, 120)
DEFAULT_TWINDOW_MAX = 7200
DEFAULT_NPIXPERSUPER = 4
DEFAULT_NTICKPERSLICE = 32
DEFAULT_NIMPERPIX = 10  # tred.plots.graph_effq.nimperpix


def _validate_shapes(
    chunk_shape,
    convo_o_shape,
    chunksum_i_shape,
    lacing,
    twindow_max,
    chunksum_readout_shape,
) -> list[str]:
    """Return a list of constraint violations (empty == OK).

    Mirrors tred.plots.graph_effq._validate_shapes line-for-line, but
    collects all errors instead of raising on the first one so the user
    can fix everything in a single iteration.
    """
    errors: list[str] = []
    chunk_shape = tuple(int(x) for x in chunk_shape)
    convo_o_shape = tuple(int(x) for x in convo_o_shape)
    chunksum_i_shape = tuple(int(x) for x in chunksum_i_shape)
    lacing = tuple(int(x) for x in lacing)

    # NOTE: the old `convo_o_shape[i] % lacing[i] == 0` constraint was
    # removed from upstream tred.plots.graph_effq._validate_shapes — it
    # was never required by the math. The mirror dropped it accordingly.
    # Linear-convolution sizing is enforced at runtime by
    # tred.convo.interlaced_symm_v2 (compares against
    # dft_shape(signal//steps, response//steps)) — that bound is
    # physically meaningful and cannot be checked here without knowing
    # the response shape; pass --response to the recommender for an
    # offline check.

    for ax, (ci, ck, co) in enumerate(zip(chunksum_i_shape, chunk_shape, convo_o_shape)):
        if ck % ci:
            errors.append(
                f"chunksum_i_shape[{ax}]={ci} must divide chunk_shape[{ax}]={ck}"
            )
        if co % ci:
            errors.append(
                f"chunksum_i_shape[{ax}]={ci} must divide convo_o_shape[{ax}]={co}"
            )

    readout_t = int(chunksum_readout_shape[-1])
    if int(twindow_max) % readout_t:
        errors.append(
            f"twindow_max={twindow_max} must be divisible by "
            f"chunksum_readout_shape[-1]={readout_t}"
        )

    return errors


def _coerce_tuple(v: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    if v is None:
        return default
    if isinstance(v, (list, tuple)):
        return tuple(int(x) for x in v)
    raise ValueError(f"expected list/tuple, got {type(v).__name__}: {v!r}")


def validate_config(cfg: dict, nimperpix_override: int | None = None) -> list[str]:
    """Run shape checks on a parsed YAML config dict.

    ``nimperpix`` is normally not present in the user's YAML — at runtime
    ``tred.plots.graph_effq.fullsim`` derives it from the response NPZ
    (``int(fres['npath'])``). Pass ``nimperpix_override`` (e.g. read from
    the same NPZ) for an accurate offline check; otherwise we fall back
    to the upstream module-level default of 10. With the lacing
    constraint gone, ``nimperpix`` only feeds chunk_shape sizing; the
    chunksum_i / chunksum_readout / twindow checks no longer involve it
    via convo_o_shape.
    """
    convo_o_shape = _coerce_tuple(cfg.get("convo_o_shape"), DEFAULT_CONVO_O_SHAPE)
    chunksum_i_shape = _coerce_tuple(cfg.get("chunksum_i_shape"), DEFAULT_CHUNKSUM_I_SHAPE)
    chunksum_readout_shape = _coerce_tuple(
        cfg.get("chunksum_readout_shape"), DEFAULT_CHUNKSUM_READOUT_SHAPE
    )
    twindow_max = int(cfg.get("twindow_max", DEFAULT_TWINDOW_MAX))
    npixpersuper = int(cfg.get("npixpersuper", DEFAULT_NPIXPERSUPER))
    ntickperslice = int(cfg.get("ntickperslice", DEFAULT_NTICKPERSLICE))
    if nimperpix_override is not None:
        nimperpix = int(nimperpix_override)
    else:
        nimperpix = int(cfg.get("nimperpix", DEFAULT_NIMPERPIX))

    # Derived from upstream tred.plots.graph_effq.runit:
    #   chunk_shape = (npixpersuper*nimperpix, npixpersuper*nimperpix, ntickperslice)
    #   lacing = torch.tensor([nimperpix, nimperpix, 1])
    chunk_shape = (npixpersuper * nimperpix, npixpersuper * nimperpix, ntickperslice)
    lacing = (nimperpix, nimperpix, 1)

    return _validate_shapes(
        chunk_shape, convo_o_shape, chunksum_i_shape,
        lacing, twindow_max, chunksum_readout_shape,
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path,
                   help="path to the rendered config YAML to validate")
    p.add_argument("--in", dest="in_path", type=Path,
                   help="alias of --config (helper-protocol form)")
    p.add_argument("--out", dest="out_path", type=Path,
                   help="if set, write {ok, errors} JSON instead of stderr")
    p.add_argument("--nimperpix", type=int, default=None,
                   help="override nimperpix (normally read from the response "
                        "NPZ as int(fres['npath']); falls back to "
                        f"{DEFAULT_NIMPERPIX} when unset)")
    p.add_argument("--response", type=Path, default=None,
                   help="response NPZ to read nimperpix from (uses npath); "
                        "ignored when --nimperpix is given")
    args = p.parse_args(argv)

    cfg_path = args.config or args.in_path
    if cfg_path is None:
        p.error("either --config or --in is required")
    cfg = yaml.safe_load(cfg_path.read_text()) or {}

    nimperpix_override: int | None = args.nimperpix
    if nimperpix_override is None and args.response is not None:
        import numpy as np
        with np.load(args.response) as fres:
            nimperpix_override = int(fres["npath"])

    errors = validate_config(cfg, nimperpix_override=nimperpix_override)

    payload = {"ok": not errors, "errors": errors, "config_path": str(cfg_path)}

    if args.out_path is not None:
        args.out_path.parent.mkdir(parents=True, exist_ok=True)
        args.out_path.write_text(json.dumps(payload, indent=2))
    else:
        if errors:
            print("shape validation FAILED:", file=sys.stderr)
            for e in errors:
                print(f"  - {e}", file=sys.stderr)
        else:
            print("shape validation OK")

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
