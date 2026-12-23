# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Gate the two corrected views using predictive entropy before observing the next token.

    uv run python -m logbooks.169-mochiko-context.conditional_bias \
      --size d768 --stage ctx65k --checkpoint CHECKPOINT --corpus PANEL --out SCORES \
      --conditions 4k 16k 32k full --sources book code --token-losses \
      --history-guard 0 --similarity-scale 16 --entropy-coefficient .25
    uv run python -m logbooks.169-mochiko-context.entropy_gate \
      --scores SCORES --corpus PANEL --coefficient .25 --compact

Beta zero is the frozen corrected two-view policy. Positive beta favors the
currently lower-entropy predictor. Negative beta is the opposite control.
Only past outcomes update evidence. Each cap mixes separately with 4K.
Deltas subtract beta zero. Lower loss and higher gain favor the gate.
First-16 and later full-loss changes use all target bytes and sum to the
total change. Intervals resample documents, pooling bytes within a domain
and weighting book and code equally. All results use teacher forcing.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .analysis import Estimate, Key, Score, _estimate
from .conditional_ensemble import BLEND_ARMS, RULE, _interval, _panel, _samples, _token_losses
from .conditional_report import TEMPERATURE, add_controls

BETAS = (0.0, 0.5, -0.5)
INITIAL = 16
CLIP_BITS = 2.0


@dataclass(frozen=True)
class Result:
    source: str
    coefficient: float
    beta: float
    short: Estimate
    full: Estimate
    g4: Estimate
    g16: Estimate | None
    delta_4k: Estimate
    delta_16k: Estimate | None
    delta_32k: Estimate | None
    delta_full: Estimate
    delta_g4: Estimate
    delta_g16: Estimate | None
    delta_full_first16: Estimate
    delta_full_after16: Estimate


def log2_odds(bits: np.ndarray, entropy: np.ndarray, beta: float) -> np.ndarray:
    """Return long/short log2 weight ratios for two [short, long] arrays in bits."""
    past = np.zeros(bits.shape[1], dtype=np.float64)
    past[1:] = bits[0, :-1] - bits[1, :-1]
    evidence, _ = lfilter([RULE.rate], [1, -RULE.retention], past, zi=np.zeros(1))
    confidence = np.clip(entropy[0] - entropy[1], -CLIP_BITS, CLIP_BITS)
    return -math.log2(RULE.ratio) + evidence + beta * confidence


def _entropies(path: Path, base: dict[Key, Score], coefficient: float) -> dict[Key, np.ndarray]:
    entropies = {}
    with path.open() as rows:
        for row in map(json.loads, rows):
            key = row["source"], row["uid"], row["condition"]
            info = row["conditional"]
            if info.get("entropy_coefficient") != coefficient or "entropy_bits" not in info:
                raise ValueError(f"Expected --entropy-coefficient {coefficient} for {key}")
            entropy = np.asarray(info["entropy_bits"], dtype=np.float64)
            if entropy.shape != (base[key].n_tokens,) or not np.isfinite(entropy).all() or np.any(entropy < 0):
                raise ValueError(f"Invalid predictive entropy for {key}")
            entropies[key] = entropy
    return entropies


def _gated(base, corrected, entropy, beta):
    total, first = {}, {}
    for key, row in base.items():
        mixed = corrected[key]
        if row.condition != "4k":
            short = row.source, row.uid, "4k"
            bits = np.stack((corrected[short], corrected[key]))
            odds = log2_odds(bits, np.stack((entropy[short], entropy[key])), beta)
            mixed = np.logaddexp2(0, odds) - np.logaddexp2(-bits[0], odds - bits[1])
        total[key] = replace(row, bits=float(mixed.sum()))
        first[key] = replace(row, bits=float(mixed[:INITIAL].sum()))
    return total, first


def compare(
    scores: Path,
    corpus: Path,
    coefficient: float,
    *,
    guard: int = 0,
    temperature: float = TEMPERATURE,
    per_source: int = 0,
) -> list[Result]:
    """Measure the incremental benefit over using only prior target outcomes for the gate."""
    base, sources, caps = _panel(scores, corpus, per_source)
    _, corrected = _token_losses(scores, base, guard, temperature)
    entropy = _entropies(scores, base, coefficient)
    pairs = [_gated(base, corrected[BLEND_ARMS[coefficient]], entropy, beta) for beta in BETAS]
    totals, first = zip(*pairs, strict=True)
    samples = _samples(base, sources, caps, [*totals, *first])
    results = []
    for source, views in samples.items():
        full, early = np.split(views["full"], 2, axis=1)
        short = views["4k"][:, : len(BETAS)]
        gain = short - full
        changes = {cap: x - x[:, :1] for cap, x in views.items()}
        for i, beta in enumerate(BETAS):
            delta = changes["full"][:, i]
            initial = early[:, i] - early[:, 0]
            results.append(
                Result(
                    source=source,
                    coefficient=coefficient,
                    beta=beta,
                    short=_estimate(short[:, i]),
                    full=_estimate(full[:, i]),
                    g4=_estimate(gain[:, i]),
                    g16=_estimate(views["16k"][:, i] - full[:, i]) if "16k" in caps else None,
                    delta_4k=_estimate(changes["4k"][:, i]),
                    delta_16k=_estimate(changes["16k"][:, i]) if "16k" in caps else None,
                    delta_32k=_estimate(changes["32k"][:, i]) if "32k" in caps else None,
                    delta_full=_estimate(delta),
                    delta_g4=_estimate(gain[:, i] - gain[:, 0]),
                    delta_g16=_estimate(changes["16k"][:, i] - delta) if "16k" in caps else None,
                    delta_full_first16=_estimate(initial),
                    delta_full_after16=_estimate(delta - initial),
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--coefficient", type=float, choices=tuple(BLEND_ARMS), required=True)
    parser.add_argument("--per-source", type=int, default=0)
    parser.add_argument("--compact", action="store_true")
    add_controls(parser)
    parser.set_defaults(history_guard=0)
    args = parser.parse_args()
    rows = compare(
        args.scores,
        args.corpus,
        args.coefficient,
        guard=args.history_guard,
        temperature=args.similarity_scale,
        per_source=args.per_source,
    )
    if args.compact:
        print("source coefficient beta | full | G4 | Δ16K | Δ32K | Δfull | ΔG4 | ΔG16 | Δfirst16 | Δlater (95% CI)")
    for row in rows:
        if args.compact:
            values = [
                row.full,
                row.g4,
                row.delta_16k,
                row.delta_32k,
                row.delta_full,
                row.delta_g4,
                row.delta_g16,
                row.delta_full_first16,
                row.delta_full_after16,
            ]
            print(f"{row.source} {row.coefficient:g} {row.beta:g}", *map(_interval, values), sep=" | ")
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
