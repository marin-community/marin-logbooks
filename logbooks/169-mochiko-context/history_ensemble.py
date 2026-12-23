# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mix all nested context windows by the predictions they made before this token.

Read native --token-losses on one fixed panel. Evaluate each cap with the same
algorithm, restricted to views available at that cap. The 4K view remains the
unmodified model. At 65K the method requires four or five prompt evaluations.
Only observed token likelihoods are needed to score a mixture of probabilities.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .analysis import RESAMPLES, SEED, Estimate, Key, Score, _check_corpus, _draws, _estimate, _select

CAPS = ("4k", "8k", "16k", "32k", "full")


@dataclass(frozen=True)
class Rule:
    ratio: float
    rate: float
    retention: float


RULES = tuple(
    Rule(ratio, rate, retention)
    for ratio in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0)
    for rate, retention in ((0.0, 0.0), (1.0, 1.0), (0.25, 0.9375))
)


def causal_bits(bits: np.ndarray, rule: Rule) -> np.ndarray:
    """Score each available cap in increasing order, starting from a fresh prior at token zero.

    The weight for k views back is proportional to ratio**k. At each new
    target, discount past evidence toward this prior, then weight each view
    by its discounted likelihood through the previous target only.
    """
    if bits.ndim != 2 or not bits.size or not np.isfinite(bits).all() or bits.min() < -1e-6:
        raise ValueError("Expected finite nonnegative losses of shape (views, tokens)")
    if not 0 < rule.ratio <= 1 or not 0 <= rule.rate <= 1 or not 0 <= rule.retention <= 1:
        raise ValueError("Invalid geometric prior, evidence rate or discount")
    # Add a shared offset to the prior so all caps can use the same cumulative sum.
    prior = -np.arange(bits.shape[0])[:, None] * math.log2(rule.ratio)
    previous = np.zeros_like(bits, dtype=np.float64)
    previous[:, 1:] = bits[:, :-1] - bits[:1, :-1]
    evidence = lfilter([rule.rate], [1.0, -rule.retention], previous, axis=1)
    log_weights = prior - evidence
    before = np.logaddexp2.accumulate(log_weights, axis=0)
    after = np.logaddexp2.accumulate(log_weights - bits, axis=0)
    return before - after


@dataclass(frozen=True)
class Result:
    source: str
    cap: str
    rule: Rule
    delta_loss: Estimate
    delta_vs_static: Estimate
    delta_gain_from_4k: Estimate


def _losses(path: Path, base: dict[Key, Score]) -> dict[Key, np.ndarray]:
    losses = {}
    with path.open() as rows:
        for raw in map(json.loads, rows):
            key = raw["source"], raw["uid"], raw["condition"]
            if key not in base:
                continue
            values = np.asarray(raw["token_bits"], dtype=np.float64)
            row = base[key]
            if values.shape != (row.n_tokens,) or not math.isclose(values.sum(), row.bits, abs_tol=1e-8, rel_tol=1e-10):
                raise ValueError(f"Inconsistent per-token losses for {key}")
            losses[key] = values
    return losses


def compare(
    path: Path, corpus: Path, caps: tuple[str, ...], sources: tuple[str, ...] = ("book", "code")
) -> list[Result]:
    """Resample documents jointly across histories and rules, pooling bytes within domains."""
    if len(caps) < 2 or caps[-1] != "full" or caps != tuple(c for c in CAPS if c in caps):
        raise ValueError("Supply an ordered subset of at least two caps ending in full")
    # With only 16K/full models the 4K score is an unmodified reference.
    # It must not contribute probability mass to either prediction.
    report = tuple(dict.fromkeys(("4k", *caps)))
    base = _select(path, report, sources)
    _check_corpus(corpus, base, report, sources, 0)
    tokens = _losses(path, base)
    variants = [base.copy() for _ in RULES]
    for row in base.values():
        if row.condition != "full":
            continue
        keys = [(row.source, row.uid, cap) for cap in caps]
        matrix = np.stack([tokens[key] for key in keys])
        for rule, variant in zip(RULES, variants, strict=True):
            totals = causal_bits(matrix, rule).sum(axis=1)
            for key, total in zip(keys, totals, strict=True):
                variant[key] = replace(base[key], bits=float(total))

    samples = {}
    for source in sources:
        for cap in report[:-1]:
            rows = [r for _, r in sorted(base.items()) if r.source == source and r.condition == cap]
            pooled = _draws(rows, [base, *variants], RESAMPLES, SEED)["micro"]
            samples[source, cap] = pooled[:, ::2]
            samples[source, "full"] = pooled[:, 1::2]
    if {"book", "code"} <= set(sources):
        for cap in report:
            samples["book_code", cap] = (samples["book", cap] + samples["code", cap]) / 2
    results = []
    for (source, cap), values in samples.items():
        short = samples[source, "4k"]
        for i, rule in enumerate(RULES, 1):
            static = 1 + RULES.index(Rule(rule.ratio, 0, 0))
            change = values[:, i] - values[:, 0]
            results.append(
                Result(
                    source,
                    cap,
                    rule,
                    _estimate(change),
                    _estimate(values[:, i] - values[:, static]),
                    _estimate(short[:, i] - short[:, 0] - change),
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--caps", nargs="+", choices=CAPS, default=CAPS, help="Active views, shortest first")
    parser.add_argument("--sources", nargs="+", choices=("book", "code", "agent"), default=("book", "code"))
    args = parser.parse_args()
    for result in compare(args.scores, args.corpus, tuple(args.caps), tuple(args.sources)):
        print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
