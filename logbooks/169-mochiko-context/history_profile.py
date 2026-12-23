# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Profile the frozen 4K plus one longer history mixture on a --token-losses file.

    uv run python -m logbooks.169-mochiko-context.history_profile \
        --scores SCORE.jsonl --corpus PANEL.jsonl.gz --caps 8k 16k 32k full

Each cap is paired with 4K independently. Start each document with one part
recent to two parts long and update only after observing each token. The
reset controls discard only the mixture's evidence every 16 or 64 tokens.
Both views still see the teacher-forced prefix. The static control keeps the prior fixed.
With the standard four caps, compare against the nested policy as well.

Loss differences are first method minus second in bits per target byte.
Each range contributes to the whole-target loss, using all documents and
all target bytes. Point estimates add across ranges. Interval endpoints need
the joint draws for the complete target.
Bootstrap documents jointly and average book and code BPB with equal weights.
Positions are tokenizer-specific. These likelihoods do not establish how
generated tokens would affect later weights or the runtime of two passes.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, SOURCES, Estimate, Key, _check_corpus, _estimate, _select
from .history_ensemble import CAPS, Rule, _losses, causal_bits

MIX = Rule(0.5, 0.25, 15 / 16)
FIXED = Rule(MIX.ratio, 0.0, 0.0)
WINDOWS = (*CAPS[:-1], "64k", "128k", "full")
RANGES = {
    "[0,1)": slice(0, 1),
    "[1,16)": slice(1, 16),
    "[16,64)": slice(16, 64),
    "[64,end)": slice(64, None),
}


@dataclass(frozen=True)
class Result:
    source: str
    cap: str
    token_range: str
    documents: int
    target_bytes: int
    range_documents: int
    range_tokens: int
    native_bpb: Estimate
    mixture_bpb: Estimate
    delta_loss: Estimate
    delta_gain_from_4k: Estimate
    delta_vs_fixed: Estimate
    fixed_minus_native: Estimate
    reset16_minus_native: Estimate
    reset64_minus_native: Estimate
    reset16_minus_mixture: Estimate
    reset64_minus_mixture: Estimate
    delta_vs_nested: Estimate | None


def _reset(bits: np.ndarray, period: int) -> np.ndarray:
    return np.concatenate([causal_bits(bits[:, i : i + period], MIX)[1] for i in range(0, bits.shape[1], period)])


def _document(
    losses: dict[Key, np.ndarray], source: str, uid: str, caps: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Return bit sums and token counts by cap and range, preserving prior evidence across range boundaries."""
    views = {c: losses[source, uid, c] for c in ("4k", *caps)}
    nested = causal_bits(np.stack(list(views.values())), MIX) if caps == CAPS[1:] else None
    totals, sizes = [], []
    for index, cap in enumerate(caps, 1):
        pair = np.stack([views["4k"], views[cap]])
        scores = [pair[1], causal_bits(pair, MIX)[1], causal_bits(pair, FIXED)[1], _reset(pair, 16), _reset(pair, 64)]
        if nested is not None:
            scores.append(nested[index])
        matrix = np.column_stack(scores)
        totals.append(matrix.sum(axis=0))
        sizes.append(len(matrix))
        if cap == "full":
            for part in RANGES.values():
                totals.append(matrix[part].sum(axis=0))
                sizes.append(len(matrix[part]))
    return np.stack(totals), np.array(sizes)


def compare(
    path: Path, corpus: Path, caps: tuple[str, ...] = CAPS[1:], sources: tuple[str, ...] = ("book", "code")
) -> list[Result]:
    """Measure two-view costs, adaptation and contributions from initial tokens on a fixed panel."""
    if not sources or len(set(sources)) != len(sources) or not set(sources) <= set(NATURAL):
        raise ValueError("Choose distinct book, code or agent sources")
    if caps != tuple(c for c in WINDOWS if c in caps) or not set(caps) - {"4k"}:
        raise ValueError("Supply distinct caps in increasing order with at least one longer than 4K")
    caps = tuple(c for c in caps if c != "4k")
    conditions = ("4k", *caps)
    base = _select(path, conditions, sources)
    _check_corpus(corpus, base, conditions, sources, 0)
    losses = _losses(path, base)
    groups = [(cap, "all") for cap in caps]
    if "full" in caps:
        groups.extend(("full", name) for name in RANGES)

    samples, counts = {}, {}
    for source in sources:
        rows = [r for _, r in sorted(base.items()) if r.source == source and r.condition == "4k"]
        n = len(rows)
        docs = [_document(losses, source, row.uid, caps) for row in rows]
        bits = np.stack([x for x, _ in docs])
        tokens = np.stack([x for _, x in docs])
        sizes = np.array([r.n_bytes for r in rows])
        # Match analysis._draws with the same paired draw across all caps, rules and target ranges.
        rng = np.random.default_rng([SEED, SOURCES.index(source)])
        weights = np.ones((RESAMPLES + 1, n))
        weights[1:] = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
        pooled = (weights @ bits.reshape(n, -1)) / (weights @ sizes[:, None])
        samples[source] = pooled.reshape(len(weights), len(groups), -1)
        counts[source] = np.column_stack(
            (np.full(len(groups), n), np.full(len(groups), sizes.sum()), (tokens > 0).sum(axis=0), tokens.sum(axis=0))
        )
    if {"book", "code"} <= set(sources):
        samples["book_code"] = (samples["book"] + samples["code"]) / 2
        counts["book_code"] = counts["book"] + counts["code"]

    results = []
    for source, draws in samples.items():
        for i, (cap, name) in enumerate(groups):
            native, mixture, fixed, reset16, reset64, *nested = draws[:, i, :].T
            results.append(
                Result(
                    source,
                    cap,
                    name,
                    *map(int, counts[source][i]),
                    native_bpb=_estimate(native),
                    mixture_bpb=_estimate(mixture),
                    delta_loss=_estimate(mixture - native),
                    delta_gain_from_4k=_estimate(native - mixture),
                    delta_vs_fixed=_estimate(mixture - fixed),
                    fixed_minus_native=_estimate(fixed - native),
                    reset16_minus_native=_estimate(reset16 - native),
                    reset64_minus_native=_estimate(reset64 - native),
                    reset16_minus_mixture=_estimate(reset16 - mixture),
                    reset64_minus_mixture=_estimate(reset64 - mixture),
                    delta_vs_nested=_estimate(mixture - nested[0]) if nested else None,
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--caps", nargs="+", choices=WINDOWS, default=CAPS[1:])
    parser.add_argument("--sources", nargs="+", choices=NATURAL, default=("book", "code"))
    args = parser.parse_args()
    for result in compare(args.scores, args.corpus, tuple(args.caps), tuple(args.sources)):
        print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
