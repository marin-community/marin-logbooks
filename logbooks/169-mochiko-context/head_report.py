# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired BPB changes after one prompt-only SGD step on the LM head or an intercept.

Use --scores SCORES.jsonl --corpus CORPUS.jsonl.gz and the scorer's --history-guard.
The default reports every rate. --select screens the head rates on the development
book/code panel. Pass the selected --rate on a separate panel or checkpoint.
Intervals resample documents at fixed settings and do not account for selection.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, Key, Score, _check_corpus, _draws, _estimate, read_scores
from .residual_report import CAPS, GUARD

ARMS = ("head", "intercept")
REFERENCE_PAIRS = 65_536
# The matched-pair coefficient multiplies (one_hot(successor) - p).
# It assumes a query identical to a key of mean squared norm and 65,536 pairs.
RATES = tuple(REFERENCE_PAIRS * shift for shift in (0.003125, 0.0125, 0.05, 0.2, 0.8))


def add_guard(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--history-guard",
        type=int,
        default=GUARD,
        choices=(0, 4096, GUARD),
        help="Exclude these most recent prompt predictions before freezing the update.",
    )


@dataclass(frozen=True)
class Result:
    source: str
    guard: int
    arm: str
    rate: float
    matched_pair_shift: float
    full: Estimate
    gain: Estimate
    delta_4k: Estimate
    delta_16k: Estimate
    delta_32k: Estimate | None
    delta_full: Estimate
    delta_gain: Estimate
    delta_gain16: Estimate
    full_minus_intercept: Estimate


def _columns(path: Path, base: dict[Key, Score], guard: int) -> list[dict[Key, Score]]:
    columns = [{} for _ in range(len(ARMS) * len(RATES))]
    with path.open() as rows:
        for raw in map(json.loads, rows):
            key = raw["source"], raw["uid"], raw["condition"]
            row = raw["head_step"]
            if (row["guard"], tuple(row["arms"]), tuple(row["rates"])) != (guard, ARMS, RATES):
                raise ValueError(f"Different head step settings for {key}")
            count = max(0, raw["prompt_tokens"] - 1 - guard)
            norm = row["mean_squared_norm"]
            if row["count"] != count or not math.isfinite(norm) or norm < 0 or (not count and norm != 0):
                raise ValueError(f"Invalid prompt normalization for {key}")
            delta = np.asarray(row["delta_bits"], dtype=np.float64)
            if delta.shape != (len(ARMS), len(RATES)) or not np.isfinite(delta).all():
                raise ValueError(f"Invalid head step grid for {key}")
            if (not count and delta.any()) or (not norm and delta[0].any()):
                raise ValueError(f"Step applied without eligible features for {key}")
            if (base[key].bits + delta < -1e-8).any():
                raise ValueError(f"Negative updated loss for {key}")
            for column, value in zip(columns, delta.ravel(), strict=True):
                column[key] = replace(base[key], bits=value)
    return columns


def compare(scores: Path, corpus: Path, *, per_source: int = 0, guard: int = GUARD) -> list[Result]:
    """Share document draws across rates, controls and windows, pooling bytes within each source."""
    base = read_scores(scores)
    sources = sorted({row.source for row in base.values()})
    caps = {row.condition for row in base.values()} - {"full"}
    if not set(sources) <= set(NATURAL) or not {"4k", "16k"} <= caps <= set(CAPS):
        raise ValueError("Expected natural sources with 4k, 16k, optional 32k and full")
    _check_corpus(corpus, base, sorted(caps), sources, per_source)
    columns = _columns(scores, base, guard)
    samples = {}
    for source in sources:
        docs = sorted(uid for src, uid, cap in base if src == source and cap == "full")
        draws = {}
        for cap in sorted(caps):
            if any((source, uid, cap) not in base for uid in docs):
                raise ValueError(f"Missing {cap} control for {source}")
            rows = [base[source, uid, cap] for uid in docs]
            paired = _draws(rows, [base, *columns], RESAMPLES, SEED)["micro"]
            draws[cap], draws["full"] = paired[:, ::2], paired[:, 1::2]
        samples[source] = draws
    if {"book", "code"} <= set(sources):
        samples["book_code"] = {cap: (samples["book"][cap] + samples["code"][cap]) / 2 for cap in (*caps, "full")}

    results = []
    for source, sample in samples.items():
        native = sample["full"][:, 0]
        gain = sample["4k"][:, 0] - native
        for k, rate in enumerate(RATES):
            intercept = sample["full"][:, 1 + len(RATES) + k]
            for i, arm in enumerate(ARMS):
                column = 1 + i * len(RATES) + k
                full = sample["full"][:, column]
                short = sample["4k"][:, column]
                middle = sample["16k"][:, column]
                results.append(
                    Result(
                        source=source,
                        guard=guard,
                        arm=arm,
                        rate=rate,
                        matched_pair_shift=rate / REFERENCE_PAIRS,
                        full=_estimate(native + full),
                        gain=_estimate(gain + short - full),
                        delta_4k=_estimate(short),
                        delta_16k=_estimate(middle),
                        delta_32k=_estimate(sample["32k"][:, column]) if "32k" in caps else None,
                        delta_full=_estimate(full),
                        delta_gain=_estimate(short - full),
                        delta_gain16=_estimate(middle - full),
                        full_minus_intercept=_estimate(full - intercept),
                    )
                )
    return results


def select_rate(results: list[Result]) -> float | None:
    """Screen pooled development point estimates, breaking full-loss ties toward smaller steps."""
    candidates = [r for r in results if r.source == "book_code" and r.arm == "head"]
    if not candidates:
        raise ValueError("Selection needs both book and code")
    feasible = [
        r
        for r in candidates
        if r.delta_full.value < 0 and r.delta_gain.value > 0 and r.delta_4k.value <= 0 and r.delta_16k.value <= 0
    ]
    return min(feasible, key=lambda r: (r.full.value, r.rate)).rate if feasible else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=0)
    add_guard(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select", action="store_true", help="Print the exploratory development rate, null if none pass.")
    mode.add_argument("--rate", type=float, choices=RATES, help="Report a frozen rate for both arms.")
    args = parser.parse_args()
    results = compare(args.scores, args.corpus, per_source=args.per_source, guard=args.history_guard)
    if args.select:
        print(json.dumps(dict(selected_rate=select_rate(results), guard=args.history_guard), allow_nan=False))
        return
    for result in results:
        if args.rate is None or args.rate == result.rate:
            print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
