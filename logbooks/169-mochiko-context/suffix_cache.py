# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure an inference-only suffix cache using teacher-forced token losses.

At token i the cache distribution counts followers j < i - guard of the
current n-token suffix. Interpolate the normalized follower distribution and
the model distribution. Use the model alone for an unseen suffix. Apply the
same rule in both contexts. The interpolation requires no hidden activations.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, _check_corpus, _draws, _estimate, _select
from .attribution import token_rows, tokenizer_for
from .corpus import Example, encode


def follower_likelihoods(prompt: list[int], target: list[int], order: int, guard: int) -> np.ndarray:
    """Return causal target probabilities under the cache, or NaN when unavailable."""
    if order < 0 or guard < 0:
        raise ValueError("Order and guard must be nonnegative")
    tokens = prompt + target
    probabilities = np.full(len(target), np.nan)
    if len(tokens) <= guard + order + 1:
        return probabilities
    # Only allocate counters for queries that will be evaluated. This affects
    # memory use only. Insert followers online as they leave the guarded window.
    queries = [tuple(tokens[i - order : i]) for i in range(len(prompt), len(tokens))]
    keys = set(queries)
    counts = defaultdict(Counter)
    totals = Counter()
    next_insert = order
    for k, query in enumerate(queries):
        i = len(prompt) + k
        while next_insert < i - guard:
            key = tuple(tokens[next_insert - order : next_insert])
            if key in keys:
                counts[key][tokens[next_insert]] += 1
                totals[key] += 1
            next_insert += 1
        if totals[query]:
            probabilities[k] = counts[query][tokens[i]] / totals[query]
    return probabilities


def interpolate(bits: np.ndarray, probabilities: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Compute bits per token for every interpolation weight in log space."""
    if (weights < 0).any() or (weights >= 1).any() or not np.isfinite(weights).all():
        raise ValueError("Weights must lie in [0, 1)")
    if bits.shape != probabilities.shape or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Invalid follower probabilities")
    mass = np.where(np.isnan(probabilities), 0.0, weights[:, None])
    with np.errstate(divide="ignore"):
        return -np.logaddexp2(np.log2(1 - mass) - bits, np.log2(mass * np.nan_to_num(probabilities)))


@dataclass(frozen=True)
class Recovery:
    source: str
    order: int
    weight: float
    short_delta: Estimate
    full_delta: Estimate
    gain: Estimate
    gain_delta: Estimate


def evaluate(
    corpus: Path, scores: Path, tokenizer, orders: list[int], weights: list[float], guard: int, condition: str
) -> list[Recovery]:
    """Evaluate matched histories and draw paired documents within each domain."""
    ref = _select(scores, [condition], NATURAL)
    _check_corpus(corpus, ref, [condition], NATURAL, 0)
    losses = token_rows(scores)
    with gzip.open(corpus, "rb") as stream:
        examples = [Example(**row) for row in map(json.loads, stream) if row["source"] in NATURAL]
    samples = {}
    for source in NATURAL:
        docs = sorted((ex for ex in examples if ex.source == source), key=lambda ex: ex.uid)
        variants = [{} for _ in range(len(orders) * len(weights))]
        for ex in docs:
            target = encode(tokenizer, ex.target)
            for name in (condition, "full"):
                prompt = encode(tokenizer, ex.prompts[name])
                key = source, ex.uid, name
                values = []
                for order in orders:
                    p = follower_likelihoods(prompt, target, order, guard)
                    values.extend(interpolate(losses[key], p, np.asarray(weights)).sum(axis=1))
                for variant, bits in zip(variants, values, strict=True):
                    variant[key] = replace(ref[key], bits=bits)
        rows = [ref[source, doc.uid, condition] for doc in docs]
        sample = _draws(rows, [ref, *variants], RESAMPLES, SEED)["micro"]
        samples[source] = sample.reshape(len(sample), -1, 2)
    samples["natural"] = np.mean(list(samples.values()), axis=0)
    result = []
    for source, sample in samples.items():
        for i, order in enumerate(orders):
            for j, weight in enumerate(weights):
                short, full = sample[:, 1 + i * len(weights) + j].T
                ds, df = (sample[:, 1 + i * len(weights) + j] - sample[:, 0]).T
                estimates = [_estimate(x) for x in (ds, df, short - full, ds - df)]
                result.append(Recovery(source, order, weight, *estimates))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--condition", default="4k")
    parser.add_argument("--guard", type=int, default=4608)
    parser.add_argument("--orders", nargs="+", type=int, default=[0, 1, 2, 3, 4, 8, 16])
    parser.add_argument("--weights", nargs="+", type=float, default=[2**-k for k in range(12, 0, -1)])
    args = parser.parse_args()
    tok = tokenizer_for(args.scores)
    for row in evaluate(args.corpus, args.scores, tok, args.orders, args.weights, args.guard, args.condition):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
