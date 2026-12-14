# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare .401 prompt cohorts and shuffled assignments on identical archived route windows."""

import argparse
import hashlib
import io
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from rigging.filesystem.storage_path import StoragePath

# Same frozen capture and BF16 expert geometry as expert_occupancy.py.
DIGEST = "01344eca1636c95b6013a7cfbf8e94e3e32b1f774d64b05707fe8cc24d487cd3"
EXPERT_BYTES = 3 * 3072**2 * 2
EXPERTS = 384
SEED = 20261214
WIDTHS = (1, 3)
RANKS = (8, 16)
SHUFFLES = 32
DEPTHS = 64
# Prediction row 0 is the last prompt position. Leave room for a width-three window.
EDGES = (1, 65, 513, 4097, 16384 - max(WIDTHS) + 1)
METRICS = (
    "distinct_bytes",
    "mean_engine_worst_rank_bytes",
    "worst_rank_bytes",
    "sum_layer_worst_rank_bytes",
    "rank_assignments_max_over_mean",
    "mean_layer_assignments_max_over_mean",
)


def read_routes(capture: str) -> np.ndarray:
    """Require the exact archive whose writer and replay reader agree on prompt-major order."""
    if "://" in capture:
        blob = StoragePath(capture).read_bytes()
    else:
        blob = Path(capture).read_bytes()
    if hashlib.sha256(blob).hexdigest() != DIGEST:
        raise ValueError("Expected the pinned .401 capture")
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        documents = archive["documents"]
        steps = archive["response_policy_steps"]
        routes = archive["routed_experts"]
    if metadata["samples_per_group"] != 8 or len(metadata["documents"]) != 2:
        raise ValueError("Expected two groups of eight responses")
    if documents.shape != (2, 262144) or np.array_equal(documents[0, :245760], documents[1, :245760]):
        raise ValueError("Expected distinct full prompts")
    if steps.shape != (16, 16384) or not np.all(steps == metadata["policy_step"]):
        raise ValueError("Expected a single frozen policy")
    if routes.shape != (16, 16384, 48, 8) or routes.dtype != np.uint16 or routes.max() >= EXPERTS:
        raise ValueError("Expected complete Mochi routes")
    if any(np.any(np.diff(np.sort(row, axis=-1), axis=-1) == 0) for row in routes):
        raise ValueError("Repeated expert within top eight")
    return routes


def partitions(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Assign all 16 rows to two engines of eight. Reuse these assignments at every depth."""
    shuffled = np.stack([rng.permutation(16) for _ in range(SHUFFLES)]).reshape(-1, 2, 8)
    mixed = np.stack([rng.permutation(8) for _ in range(2 * SHUFFLES)]).reshape(-1, 2, 2, 4)
    balanced = np.concatenate((mixed[:, 0], mixed[:, 1] + 8), axis=2)
    return {"same": np.arange(16).reshape(1, 2, 8), "shuffled": shuffled, "balanced": balanced}


def counts(windows: np.ndarray, order: np.ndarray, experts: int) -> np.ndarray:
    """Count assignments by partition, engine, layer, expert for [response, width, layer, top-k]."""
    partitions, engines, _ = order.shape
    layers = windows.shape[2]
    indices = windows[order].transpose(0, 1, 4, 2, 3, 5).reshape(partitions * engines * layers, -1)
    offsets = np.arange(len(indices), dtype=np.int32) * experts
    histogram = np.bincount((indices + offsets[:, None]).ravel(), minlength=len(indices) * experts)
    return histogram.reshape(partitions, engines, layers, experts)


def metrics(histogram: np.ndarray, ep: int) -> np.ndarray:
    """Compute maxima within each paired step, including layer-by-layer straggler proxies."""
    partitions, engines, layers, experts = histogram.shape
    ranked = histogram.reshape(partitions, engines, layers, ep, experts // ep)
    weight_bytes = np.count_nonzero(ranked, axis=-1) * EXPERT_BYTES
    assignments = ranked.sum(axis=-1)
    rank_bytes = weight_bytes.sum(axis=2)
    rank_load = assignments.sum(axis=2)
    return np.column_stack(
        (
            rank_bytes.sum(axis=(1, 2)),
            rank_bytes.max(axis=2).mean(axis=1),
            rank_bytes.max(axis=(1, 2)),
            weight_bytes.max(axis=(1, 3)).sum(axis=1),
            rank_load.max(axis=(1, 2)) / rank_load.mean(axis=(1, 2)),
            (assignments.max(axis=(1, 3)) / assignments.mean(axis=(1, 3))).mean(axis=1),
        )
    )


def evaluate(routes: np.ndarray):
    """Use uniform starts without replacement per stratum, paired across widths, EP and arms."""
    rng = np.random.default_rng(SEED)
    arms = partitions(rng)
    order = np.concatenate(list(arms.values()))
    if not np.all(np.sort(order.reshape(len(order), -1)) == np.arange(len(routes))):
        raise ValueError("A partition duplicated or omitted a response")
    boundaries = np.cumsum([len(arm) for arm in arms.values()])[:-1]
    strata = []
    for lo, hi in pairwise(EDGES):
        starts = rng.choice(hi - lo, DEPTHS, replace=False) + lo
        totals = np.zeros((len(WIDTHS), len(RANKS), len(arms), len(METRICS)))
        for start in starts:
            for i, width in enumerate(WIDTHS):
                histogram = counts(routes[:, start : start + width], order, EXPERTS)
                if not np.all(histogram.sum(axis=-1) == 8 * width * routes.shape[-1]):
                    raise ValueError("Unequal assignment counts")
                for j, ep in enumerate(RANKS):
                    values = metrics(histogram, ep)
                    totals[i, j] += [part.mean(axis=0) for part in np.split(values, boundaries)]
        strata.append((lo, hi, totals / DEPTHS))

    # Weight by eligible starts, since the early decode bins are oversampled.
    pooled = np.average([values for _, _, values in strata], axis=0, weights=np.diff(EDGES))
    for lo, hi, values in [*strata, (EDGES[0], EDGES[-1], pooled)]:
        for i, width in enumerate(WIDTHS):
            for j, ep in enumerate(RANKS):
                means = values[i, j]
                yield {
                    "start": lo,
                    "stop_exclusive": hi,
                    "width": width,
                    "ep": ep,
                    "arms": {
                        name: dict(zip(METRICS, row.tolist(), strict=True))
                        for name, row in zip(arms, means, strict=True)
                    },
                    "same_vs_shuffled_pct": dict(zip(METRICS, (100 * (means[0] / means[1] - 1)).tolist(), strict=True)),
                }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, help="Local .401 NPZ or authorized in-region URI")
    args = parser.parse_args()
    routes = read_routes(args.capture)
    print("COHORT_CAPTURE", DIGEST, SEED, DEPTHS, SHUFFLES, flush=True)
    for row in evaluate(routes):
        print("COHORT", json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
