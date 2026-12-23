# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare paired AgenticBPB caps on whole calls with a repository bootstrap."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .agent_score import CAPS, PANEL_DIGEST
from .analysis import ATTENTION_FIELDS, RESAMPLES, SEED, _estimate
from .transfer import contrasts


@dataclass(frozen=True)
class Calls:
    repo: int
    history: tuple[int, ...]
    sizes: tuple[int, ...]
    bits: np.ndarray


def read(path: Path, caps: tuple[str, str]) -> dict[str, Calls]:
    """Match identical arguments at each cap for one checkpoint."""
    rows: dict[str, dict[str, dict]] = defaultdict(dict)
    runs = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            cap, uid = row["condition"], row["uid"]
            if row["dataset_hash"] != PANEL_DIGEST or row["source"] != "argument" or cap in rows[uid]:
                raise ValueError("Mixed panels or duplicate cap")
            if not 0 <= row["max_logit_change"] <= 0.001:
                raise ValueError("Failed causal check")
            rows[uid][cap] = row
            runs.add(tuple(row.get(k) for k in ("checkpoint", "size", *ATTENTION_FIELDS)))
    if len(runs) != 1:
        raise ValueError(f"Expected one checkpoint and scorer per file in {path}")
    results = {}
    for uid, by_cap in rows.items():
        a, b = [by_cap[c] for c in caps]
        if any(a[k] != b[k] for k in ("repo", "common_history", "call_bytes", "tokens", "argument_tokens")):
            raise ValueError("Misaligned tool calls across caps")
        bits = np.array([a["call_bits"], b["call_bits"]], dtype=float).T
        if (
            bits.shape != (len(a["call_bytes"]), 2)
            or not np.isfinite(bits).all()
            or len(a["common_history"]) != len(bits)
        ):
            raise ValueError("Misaligned or invalid tool scores")
        results[uid] = Calls(a["repo"], tuple(a["common_history"]), tuple(a["call_bytes"]), bits)
    totals = (
        len(rows),
        len({x.repo for x in results.values()}),
        sum(len(x.sizes) for x in results.values()),
        sum(sum(x.sizes) for x in results.values()),
    )
    if totals != (495, 66, 16386, 6968299):
        raise ValueError(f"Incomplete public dev set {totals}")
    return results


def paired_repositories(arms: list[dict[str, Calls]], start: int, resamples: int = RESAMPLES):
    """Sample repositories jointly and recompute pooled ratios including all their calls."""
    reference = arms[0]
    if any(arm.keys() != reference.keys() for arm in arms):
        raise ValueError("Mismatched sessions")
    repos = sorted({x.repo for x in reference.values()})
    groups = {r: i for i, r in enumerate(repos)}
    totals = np.zeros((len(repos), len(arms), 2))
    sizes = np.zeros(len(repos), dtype=np.int64)
    calls = 0
    for uid, item in reference.items():
        group = groups[item.repo]
        keep = np.asarray(item.history) >= start
        calls += int(keep.sum())
        sizes[group] += np.asarray(item.sizes, dtype=np.int64)[keep].sum()
        for j, arm in enumerate(arms):
            other = arm[uid]
            if (item.repo, item.sizes, item.history) != (other.repo, other.sizes, other.history):
                raise ValueError("Mismatched calls or histories")
            totals[group, j] += other.bits[keep].sum(axis=0)
    n = len(repos)
    weights = np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), size=resamples)
    weights = np.vstack([np.ones(n, dtype=np.int64), weights])
    denominators = weights @ sizes
    if np.any(denominators <= 0):
        raise ValueError("Empty resample in repository bootstrap")
    draws = np.einsum("br,rac->bac", weights, totals) / denominators[:, None, None]
    return {"start": start, "bytes": int(sizes.sum()), "calls": calls, "repos": int((sizes > 0).sum())}, draws


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caps", nargs=2, choices=CAPS, required=True)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    recent, full = args.caps
    if CAPS[recent] >= CAPS[full]:
        parser.error("Use increasing context caps")
    arms = [read(p, (recent, full)) for p in args.paths]
    for start in (0, CAPS[recent]):
        cohort, draws = paired_repositories(arms, start)
        for j, p in enumerate(args.paths):
            short, long = draws[:, j, :].T
            scores = {"recent": _estimate(short), "full": _estimate(long), "gain": _estimate(short - long)}
            row = {"file": p.name, "caps": args.caps, **cohort, **{k: asdict(s) for k, s in scores.items()}}
            if j:
                row["vs_reference"] = {x.metric: asdict(x.change) for x in contrasts(draws[:, [0, j]], None)}
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
