# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare a third retrieval view with the frozen native 4K/full probability mixture.

Use retrieval_view output. Each control receives the same 1/8 prior, leaving
7/24 on short and 14/24 on full. Each new document starts at those weights.
Negative loss differences and positive gain differences favor the candidate.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .analysis import RESAMPLES, SEED, Estimate, Key, Score, _check_corpus, _draws, _estimate, read_scores
from .conditional_ensemble import RULE
from .history_ensemble import _losses, causal_bits
from .retrieval_view import BLOCK, COUNT, EXPERTS, NATIVE, QUERY


def three_way_bits(bits: np.ndarray, *, mass: float = 1 / 8) -> np.ndarray:
    """Mix [4K, full, expert] log losses with a one-token delay on evidence."""
    if bits.ndim != 2 or bits.shape[0] != 3 or not bits.size or not np.isfinite(bits).all() or bits.min() < -1e-6:
        raise ValueError("Expected finite nonnegative losses from three views")
    if not 0 < mass < 1:
        raise ValueError("The third view needs a prior strictly between zero and one")
    long = (1 - mass) / (1 + RULE.ratio)
    prior = np.log2([long * RULE.ratio, long, mass])[:, None]
    # The leading zero excludes the token being predicted. Subtracting the
    # shared short loss stabilizes the filter without changing the odds.
    evidence = lfilter([0, RULE.rate], [1, -RULE.retention], bits - bits[:1], axis=1)
    log_weights = prior - evidence
    return np.logaddexp2.reduce(log_weights, axis=0) - np.logaddexp2.reduce(log_weights - bits, axis=0)


def _checked_tokens(path: Path, base: dict[Key, Score]):
    tokens = _losses(path, base)
    with path.open() as rows:
        records = {(r["source"], r["uid"], r["condition"]): r for r in map(json.loads, rows)}
    for source, uid, cap in base:
        if cap != "full":
            continue
        short, full = (records[source, uid, name] for name in NATIVE)
        lengths = set()
        for name in EXPERTS:
            key = source, uid, name
            if key not in records:
                raise ValueError(f"Missing matched expert for {key}")
            row = records[key]
            selection = row["retrieval"]
            offsets = selection["starts"]
            end = selection["prefix_tokens"]
            lengths.add(end)
            if (
                selection["short_hash"] != short["prompt_hash"]
                or selection["full_hash"] != full["prompt_hash"]
                or selection["block_tokens"] != BLOCK
                or selection["query_tokens"] != QUERY
                or row["prompt_tokens"] != short["prompt_tokens"] + COUNT * BLOCK
                or row["prompt_tokens"] + row["n_tokens"] > 8192
                or len(offsets) != COUNT
                or offsets != sorted(set(offsets))
                or any(i < 0 or i + BLOCK > end or (end - i) % BLOCK for i in offsets)
                or (name == "contiguous" and offsets != list(range(end - COUNT * BLOCK, end, BLOCK)))
            ):
                raise ValueError(f"Mismatched histories or block selection for {key}")
        if len(lengths) != 1:
            raise ValueError(f"Different candidate pools for {source}/{uid}")
    return tokens


@dataclass(frozen=True)
class Result:
    source: str
    expert: str
    short: Estimate
    native_full: Estimate
    two_view: Estimate
    expert_alone: Estimate
    three_view: Estimate
    gain: Estimate
    delta_vs_two: Estimate
    delta_gain_vs_two: Estimate
    delta_vs_random: Estimate
    delta_vs_contiguous: Estimate


def compare(scores: Path, corpus: Path, *, per_source: int = 0) -> list[Result]:
    """Estimate paired BPB changes with document draws shared by controls and experts."""
    base = read_scores(scores)
    sources = sorted({s.source for s in base.values()})
    if set(sources) - {"book", "code"} or {s.condition for s in base.values()} != {*NATIVE, *EXPERTS}:
        raise ValueError("Use a complete book/code retrieval_view score file")
    native = {k: row for k, row in base.items() if row.condition in NATIVE}
    _check_corpus(corpus, native, NATIVE, sources, per_source)
    tokens = _checked_tokens(scores, base)
    variants = {name: native.copy() for name in ("two", *EXPERTS, *(f"{v}_alone" for v in EXPERTS))}
    for key, row in native.items():
        if row.condition != "full":
            continue
        short, full = (tokens[row.source, row.uid, name] for name in NATIVE)
        two = causal_bits(np.stack((short, full)), RULE)[-1]
        variants["two"][key] = replace(row, bits=float(two.sum()))
        for expert in EXPERTS:
            extra = tokens[row.source, row.uid, expert]
            three = three_way_bits(np.stack((short, full, extra)))
            variants[expert][key] = replace(row, bits=float(three.sum()))
            variants[f"{expert}_alone"][key] = replace(row, bits=float(extra.sum()))

    samples = {}
    for source in sources:
        rows = [r for _, r in sorted(native.items()) if r.source == source and r.condition == "4k"]
        samples[source] = _draws(rows, [native, *variants.values()], RESAMPLES, SEED)["micro"]
    if len(sources) == 2:
        samples["book_code"] = (samples["book"] + samples["code"]) / 2
    results = []
    for source, sample in samples.items():
        short, full = sample[:, 0], sample[:, 1]
        views = dict(zip(variants, sample[:, 3::2].T, strict=True))
        for expert in EXPERTS:
            value = views[expert]
            results.append(
                Result(
                    source=source,
                    expert=expert,
                    short=_estimate(short),
                    native_full=_estimate(full),
                    two_view=_estimate(views["two"]),
                    expert_alone=_estimate(views[f"{expert}_alone"]),
                    three_view=_estimate(value),
                    gain=_estimate(short - value),
                    delta_vs_two=_estimate(value - views["two"]),
                    delta_gain_vs_two=_estimate(views["two"] - value),
                    delta_vs_random=_estimate(value - views["random"]),
                    delta_vs_contiguous=_estimate(value - views["contiguous"]),
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=0)
    args = parser.parse_args()
    for result in compare(args.scores, args.corpus, per_source=args.per_source):
        print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
