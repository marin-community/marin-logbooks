# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare whole prompt groups against shuffled responses at matched decode positions on DA7 s2."""

import argparse
import hashlib
import io
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from expert_cohorts import EXPERT_BYTES, EXPERTS, METRICS, SEED, counts, metrics
from rigging.filesystem.buckets import filesystem_for

BANK_MANIFEST = "e125c2c966211399213d49614a0d88471a9fc354fc48027fd0138e981400bb7b"
ROUTE_MANIFEST = "e4081536ef5e44c113ef233597023b20decdba19b25cfff7bb27b1a84f4d6e35"
RUN = "runs/da7-mochi-01a269e2-r1"
DEPTHS = 16
TRIALS = 64
PINNED_SAMPLES = {
    "late": "2be6d0dad8e9df89545e1ad1c4aaccbbb5946144e03cae1f20faf8cb697f88f3",
    "early": "7e5ca734696b11bf0b9b015fab77c5bdbad3655e507849288ed94bc3682ea3d4",
}
GROUP = 8
LAYERS = 48
TOP_K = 8
ROW_BYTES = 2 * LAYERS * TOP_K


def pinned(uri: str, digest: str) -> bytes:
    fs, path = filesystem_for(uri)
    data = fs.cat_file(path)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Frozen object digest mismatch")
    return data


def inputs(bank: str) -> tuple[dict, np.ndarray, np.ndarray]:
    entry = json.loads(pinned(f"{bank}/frozen-v1/manifest.json", BANK_MANIFEST))["bank"][1]
    parquet = pinned(f"{bank}/frozen-v1/{entry['filename']}", entry["sha256"])
    rows = pq.read_table(io.BytesIO(parquet), use_threads=False)
    route = json.loads(pinned(f"{bank}/{RUN}/routes/s2.json", ROUTE_MANIFEST))
    ids = rows["rollout_id"].to_pylist()
    lengths = pc.list_value_length(rows["response_token_ids"]).to_numpy()
    if (
        entry["step"] != 2
        or route["step"] != 2
        or route["versions"] != [1]
        or len(set(ids)) != 1024
        or hashlib.sha256("\n".join(ids).encode()).hexdigest() != route["ids"]
        or route["shape"] != [sum(lengths.tolist()), LAYERS, TOP_K]
        or route["geometry"]["experts"] != EXPERTS
        or sum(p["bytes"] for p in route["parts"]) != lengths.sum() * ROW_BYTES
    ):
        raise ValueError("Expected DA7 s2 reconstructed routes in bank order")
    groups = defaultdict(list)
    for i, uid in enumerate(rows["native_uid"].to_pylist()):
        groups[uid].append(i)
    order = np.array(list(groups.values()))
    if order.shape != (128, GROUP):
        raise ValueError("Expected 128 prompt groups of eight")
    signatures = set()
    for group in order:
        prompts = {rows["prompt_token_ids"][int(i)].values.to_numpy().tobytes() for i in group}
        if len(prompts) != 1:
            raise ValueError("One uid has multiple prompts")
        signatures.update(prompts)
    if len(signatures) != 128:
        raise ValueError("Expected distinct prompts across all groups")
    return route, lengths, order


def windows(bank: str, cache: Path) -> None:
    """Read a few adjacent positions per trajectory with byte ranges. Local cache is private."""
    route, lengths, groups = inputs(bank)
    parts = route["parts"]
    boundaries = np.cumsum([0] + [part["bytes"] for part in parts])
    offsets = np.cumsum(np.r_[0, lengths[:-1]])
    fs, prefix = filesystem_for(f"{bank}/{RUN}")
    rng = np.random.default_rng(SEED)
    minimum = lengths[groups].min(axis=1)
    late = groups[minimum >= 2048]
    late_starts = rng.integers(257, minimum[minimum >= 2048] - DEPTHS + 1)

    def sample(start: int) -> np.ndarray:
        left = int(start) * ROW_BYTES
        right = left + DEPTHS * ROW_BYTES
        data = bytearray()
        while left < right:
            part = np.searchsorted(boundaries, left, side="right") - 1
            stop = min(right, int(boundaries[part + 1]))
            base = int(boundaries[part])
            chunk = fs.cat_file(f"{prefix}/{parts[part]['key']}", start=left - base, end=stop - base)
            if len(chunk) != stop - left:
                raise ValueError("Incomplete route range")
            data.extend(chunk)
            left = stop
        routes = np.frombuffer(data, dtype="<i2").reshape(DEPTHS, LAYERS, TOP_K)
        if routes.min() < 0 or routes.max() >= EXPERTS or np.any(np.diff(np.sort(routes, axis=-1), axis=-1) == 0):
            raise ValueError("Invalid top-k")
        return routes

    if minimum.min() <= DEPTHS or len(late) < 48:
        raise ValueError("Insufficient complete response groups")
    for name, starts in (("late", offsets[late] + late_starts[:, None]), ("early", offsets[groups] + 1)):
        with ThreadPoolExecutor(max_workers=8) as pool:
            samples = np.stack(list(pool.map(sample, starts.ravel())))
        digest = hashlib.sha256(samples.tobytes()).hexdigest()
        print(name, "samples", samples.shape, digest, flush=True)
        np.save(cache / f"{name}.npy", samples, allow_pickle=False)


def splits(rng: np.random.Generator, size: int, clients: int) -> np.ndarray:
    """Pair two engines on exactly the same responses for every draw and depth."""
    cohorts = np.arange(size).reshape(-1, GROUP)
    paired = []
    for _ in range(TRIALS):
        intact = rng.permutation(cohorts)[: 2 * clients // GROUP]
        shuffled = rng.permutation(intact.ravel())
        paired.append([intact.reshape(2, clients), shuffled.reshape(2, clients)])
    assignments = np.array(paired)
    ids = np.sort(assignments.reshape(TRIALS, 2, -1), axis=2)
    if np.any(ids[:, 0] != ids[:, 1]) or np.any(np.diff(ids, axis=2) <= 0):
        raise ValueError("Unmatched response sets")
    return assignments


def evaluate(samples: np.ndarray, clients: int, ep: int) -> dict:
    rng = np.random.default_rng(SEED)
    assignment = splits(rng, len(samples), clients)
    order = assignment.reshape(-1, 2, clients)
    stats = []
    for depth in range(DEPTHS):
        hist = counts(samples[:, depth : depth + 1], order, EXPERTS)
        if not np.all(hist.sum(axis=-1) == clients * TOP_K):
            raise ValueError("Unmatched expert assignments")
        by_rank = hist.reshape(-1, 2, LAYERS, ep, EXPERTS // ep)
        local_skew = by_rank.sum(axis=-1).max(axis=-1).mean(axis=(1, 2)) / (clients * TOP_K / ep)
        values = np.column_stack((metrics(hist, ep), local_skew))
        stats.append(values.reshape(TRIALS, 2, -1))
    labels = (*METRICS, "mean_engine_layer_assignment_skew")
    draws = np.mean(stats, axis=0)
    same, shuffled = draws.mean(axis=0)
    return {
        "clients_per_engine": clients,
        "ep": ep,
        "grouped": dict(zip(labels, same.tolist(), strict=True)),
        "shuffled": dict(zip(labels, shuffled.tolist(), strict=True)),
        "pct": dict(zip(labels, (100 * (same / shuffled - 1)).tolist(), strict=True)),
        "grouped_lower_count": dict(zip(labels, (draws[:, 0] < draws[:, 1]).sum(axis=0).tolist(), strict=True)),
    }


def paired_footprint(samples: np.ndarray) -> dict:
    """Compare one EP16 and two EP8 replicas on identical 192-response draws."""
    order = splits(np.random.default_rng(SEED), len(samples), 96)[:, 1]
    observations = []
    for depth in range(DEPTHS):
        split = counts(samples[:, depth : depth + 1], order, EXPERTS)
        combined = split.sum(axis=1, keepdims=True)
        assert np.all(combined.sum(axis=-1) == 192 * TOP_K)
        observations.append([metrics(combined, 16), metrics(split, 8)])
    values = np.mean(observations, axis=(0, 2))
    result = {}
    for layout, engines, row in zip(("ep16", "two_ep8"), (1, 2), values, strict=True):
        totals = dict(zip(METRICS, row.tolist(), strict=True))
        active = totals["distinct_bytes"] / EXPERT_BYTES / LAYERS
        result[layout] = dict(
            active_experts_per_layer_per_engine=active / engines,
            assignments_per_active_expert=192 * TOP_K / active,
            mean_gib_per_rank=totals["distinct_bytes"] / 16 / 2**30,
            worst_rank_gib=totals["worst_rank_bytes"] / 2**30,
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Private directory for sampled route rows")
    parser.add_argument("--bank", help="Authorized DA7 root, omit for a local cache")
    args = parser.parse_args()
    if args.bank:
        args.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        windows(args.bank, args.cache)
    for name in ("late", "early"):
        samples = np.load(args.cache / f"{name}.npy", allow_pickle=False)
        digest = hashlib.sha256(samples.tobytes()).hexdigest()
        if digest != PINNED_SAMPLES[name] or samples.shape[1:] != (DEPTHS, LAYERS, TOP_K) or samples.dtype != "<i2":
            raise ValueError("Unexpected DA7 route slices")
        print("DA7_SAMPLE", name, digest, flush=True)
        print("DA7_PAIRED", name, json.dumps(paired_footprint(samples), allow_nan=False), flush=True)
        for clients in (96, 192):
            for ep in (8, 16):
                row = evaluate(samples, clients, ep)
                print("DA7_COST", name, json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
