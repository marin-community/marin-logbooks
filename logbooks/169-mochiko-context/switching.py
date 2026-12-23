# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare two-view switching against fixed controls on saved teacher-forced token losses.

    uv run python -m logbooks.169-mochiko-context.switching \
        --scores SCORE.jsonl --corpus PANEL.jsonl.gz --compact

Supply measure --token-losses for Mochiko or Qwen. For conditional_bias
--token-losses with guard 0 and similarity scale 16, add --coefficient .125
or .25 to evaluate both native and corrected probabilities. Each cap starts
from fresh 1:2 odds for 4K versus that cap. After observing a token, give
1/8 of the posterior mass back to the prior. The controls are the frozen
discounted rule, log odds with matching rate and retention, switching weights
delayed by 16 additional tokens, and the longer view alone.

A null reference reports switching levels. Other rows subtract the reference
within the same correction setting. Full loss through token 16 and thereafter
uses all target bytes as denominator. Token ranges are tokenizer-specific.
Resample documents jointly across policies, pooling bytes by source and then
weighting book and code equally when present together.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import NATURAL, Estimate, Key, Score, _check_corpus, _estimate, read_scores
from .conditional_ensemble import BLEND_ARMS, RULE, _interval, _panel, _samples, _token_losses
from .conditional_report import TEMPERATURE
from .history_ensemble import Rule, _losses, causal_bits
from .history_profile import WINDOWS

PRIOR = 1 / (1 + RULE.ratio)
SHARE = 1 / 8
DELAY = 16
INITIAL = 16
MATCHED = Rule(RULE.ratio, 1.0, 1 - SHARE)
REFERENCES = (None, "frozen", "matched", "delayed", "single")


@dataclass(frozen=True)
class Result:
    source: str
    coefficient: float
    reference: str | None
    bpb: dict[str, Estimate]
    g4: Estimate
    g16: Estimate | None
    g64: Estimate | None
    full_first16: Estimate
    full_after16: Estimate


def long_weights(bits: np.ndarray) -> np.ndarray:
    """Return long-view mass before each observation for [short, long] bit losses."""
    # A common scale cancels in the posterior. Keep one likelihood at 1 even
    # when both observed tokens are too improbable for exp2(-bits).
    short, long = np.exp2(bits.min(axis=0) - bits)
    weights = np.full(len(short), PRIOR)
    for i in range(len(short) - 1):
        p = weights[i] * long[i]
        posterior = p / (p + (1 - weights[i]) * short[i])
        weights[i + 1] = (1 - SHARE) * posterior + SHARE * PRIOR
    return weights


def _policies(bits: np.ndarray) -> tuple[np.ndarray, ...]:
    frozen = causal_bits(bits, RULE)[1]
    weights = long_weights(bits)
    delayed = np.full_like(weights, PRIOR)
    delayed[DELAY:] = weights[:-DELAY]

    def mixture(w):
        return -np.logaddexp2(np.log2(1 - w) - bits[0], np.log2(w) - bits[1])

    return mixture(weights), frozen, causal_bits(bits, MATCHED)[1], mixture(delayed), bits[1]


def _paired_draws(base: dict[Key, Score], sources: list[str], caps: list[str], losses: dict[Key, np.ndarray]):
    totals = [{} for _ in REFERENCES]
    first = [{} for _ in REFERENCES]
    for key, row in base.items():
        if row.condition == "4k":
            policies = (losses[key],) * len(REFERENCES)
        else:
            short = losses[row.source, row.uid, "4k"]
            policies = _policies(np.stack((short, losses[key])))
        for total, initial, bits in zip(totals, first, policies, strict=True):
            total[key] = replace(row, bits=float(bits.sum()))
            initial[key] = replace(row, bits=float(bits[:INITIAL].sum()))
    return _samples(base, sources, caps, [*totals, *first])


def _contrasts(draws: np.ndarray) -> np.ndarray:
    """Keep the switch level first and subtract each reference within every paired draw."""
    return np.column_stack((draws[:, 0], draws[:, :1] - draws[:, 1:]))


def compare(scores: Path, corpus: Path, coefficient: float | None = None, *, per_source: int = 0) -> list[Result]:
    """Compare switching to the same single and paired views, separately for each history cap."""
    if coefficient is None:
        # Ordinary panels can include 8K and unrelated retrieval tasks.
        base = {k: r for k, r in read_scores(scores).items() if r.source in NATURAL and r.condition in WINDOWS}
        sources = sorted({r.source for r in base.values()})
        if not sources:
            raise ValueError("Expected book, code or agent continuations")
        caps = sorted({r.condition for r in base.values()} - {"full"})
        _check_corpus(corpus, base, caps, sources, per_source)
        try:
            variants = {0.0: _losses(scores, base)}
        except KeyError as error:
            raise ValueError("Supply scores with --token-losses") from error
    else:
        base, sources, caps = _panel(scores, corpus, per_source)
        native, corrected = _token_losses(scores, base, guard=0, temperature=TEMPERATURE)
        variants = {0.0: native, coefficient: corrected[BLEND_ARMS[coefficient]]}

    results = []
    for strength, losses in variants.items():
        samples = _paired_draws(base, sources, caps, losses)
        for source, views in samples.items():
            levels = {cap: _contrasts(views[cap][:, : len(REFERENCES)]) for cap in WINDOWS if cap in views}
            full = levels["full"]
            first = _contrasts(views["full"][:, len(REFERENCES) :])
            for i, reference in enumerate(REFERENCES):
                results.append(
                    Result(
                        source=source,
                        coefficient=strength,
                        reference=reference,
                        bpb={cap: _estimate(values[:, i]) for cap, values in levels.items()},
                        g4=_estimate(levels["4k"][:, i] - full[:, i]),
                        g16=_estimate(levels["16k"][:, i] - full[:, i]) if "16k" in levels else None,
                        g64=_estimate(levels["64k"][:, i] - full[:, i]) if "64k" in levels else None,
                        full_first16=_estimate(first[:, i]),
                        full_after16=_estimate(full[:, i] - first[:, i]),
                    )
                )
    return results


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--coefficient", type=float, choices=tuple(BLEND_ARMS))
    parser.add_argument("--per-source", type=int, default=0)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args(argv)
    rows = compare(args.scores, args.corpus, args.coefficient, per_source=args.per_source)
    if args.compact:
        caps = " | ".join(rows[0].bpb)
        print(f"source coefficient contrast | {caps} | G4 | G16 | G64 | full first16 | full later (95% CI)")
    for row in rows:
        if args.compact:
            label = f"switch - {row.reference}" if row.reference else "switch"
            values = [*row.bpb.values(), row.g4, row.g16, row.g64, row.full_first16, row.full_after16]
            print(f"{row.source} {row.coefficient:g} {label}", *map(_interval, values), sep=" | ")
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
