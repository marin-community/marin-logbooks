# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate the active expert matrices from recorded routes. No HBM measurements."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from rigging.filesystem.storage_path import StoragePath

DIGEST = "01344eca1636c95b6013a7cfbf8e94e3e32b1f774d64b05707fe8cc24d487cd3"
EXPERT_GIB = 3 * 3072 * 3072 * 2 / 2**30
TRIALS = 256
CLIENTS = (16, 42, 64, 85, 128)
WIDTHS = (1, 3, 5, 9)
RANKS = (8, 16)


def active(routes, starts, width):
    """Number of unique experts per layer, union over the sampled windows."""
    rows = routes[starts[:, None] // routes.shape[1], starts[:, None] % routes.shape[1] + np.arange(width)]
    layers = routes.shape[2]
    flat = rows.astype(np.int32) + (384 * np.arange(layers, dtype=np.int32))[:, None]
    return np.bincount(flat.ravel(), minlength=384 * layers).reshape(layers, 384) > 0


def evaluate(routes):
    """Use common random starts across all widths, leaving space for width nine."""
    rng = np.random.default_rng(20261214)
    for concurrency in CLIENTS:
        draws = rng.integers(routes.shape[0] * (routes.shape[1] - 8), size=(TRIALS, concurrency))
        draws += (draws // (routes.shape[1] - 8)) * 8
        previous = 0
        for width in WIDTHS:
            seen = np.stack([active(routes, draw, width) for draw in draws])
            assert seen.mean() >= previous
            previous = float(seen.mean())
            for ep in RANKS:
                per_rank = seen.reshape(TRIALS, 48, ep, -1).sum(axis=(1, 3)) * EXPERT_GIB
                yield dict(
                    clients=concurrency,
                    width=width,
                    ep=ep,
                    active=previous,
                    mean_gib=float(per_rank.mean()),
                    mean_max_gib=float(per_rank.max(axis=1).mean()),
                )


def check_grid(rows):
    """Validate a private JSON array of aggregate FOOTPRINT rows."""
    grid = {(r["clients"], r["width"], r["ep"]): r for r in rows}
    expected = {(n, w, e) for n in CLIENTS for w in WIDTHS for e in RANKS}
    if len(rows) != len(grid) or set(grid) != expected:
        raise ValueError("Expected the full grid once per arm")
    for clients in CLIENTS:
        previous = 0
        for width in WIDTHS:
            fraction = grid[clients, width, 16]["active"]
            if not previous <= fraction <= 1:
                raise ValueError("Inconsistent nested widths")
            previous = fraction
            for ep in RANKS:
                row = grid[clients, width, ep]
                full = 384 * 48 * EXPERT_GIB / ep
                if row["active"] != fraction or not math.isclose(row["mean_gib"], fraction * full):
                    raise ValueError("Inconsistent active fraction or rank footprint")
                if not 0 < row["mean_gib"] <= row["mean_max_gib"] <= full:
                    raise ValueError("Invalid rank maximum")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", help="Authorized local-region frozen CP4 archive")
    mode.add_argument("--results", type=Path, help="Private local JSON array of footprint aggregates")
    args = parser.parse_args()
    if args.results:
        check_grid(json.loads(args.results.read_bytes()))
        print("All forty aggregate records are consistent")
        return
    blob = StoragePath(args.capture).read_bytes()
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("Unexpected frozen CP4 archive")
    with np.load(io.BytesIO(blob), allow_pickle=False) as bank:
        routes = bank["routed_experts"]
    assert routes.shape == (16, 16384, 48, 8) and routes.dtype == np.uint16
    assert routes.max() < 384
    assert all(np.all(np.diff(np.sort(row, axis=-1)) != 0) for row in routes)
    print("ROUTE_FOOTPRINT", DIGEST, TRIALS, flush=True)
    records = list(evaluate(routes))
    check_grid(records)
    for row in records:
        print("FOOTPRINT", json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
