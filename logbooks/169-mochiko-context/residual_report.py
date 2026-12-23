# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired BPB changes from document-specific logit biases. Negative loss changes favor the intervention."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import RESAMPLES, SEED, Estimate, _check_corpus, _draws, _estimate, read_scores

CAPS = ("4k", "16k", "32k")
GUARD = 16_384
SMOOTHING = 0.5
STRENGTHS = (0.125, 0.25, 0.5, 1.0)


@dataclass(frozen=True)
class Result:
    source: str
    strength: float
    full: Estimate
    gain: Estimate
    full_derivative_at_zero: Estimate
    delta_4k: Estimate
    delta_16k: Estimate
    delta_32k: Estimate | None
    delta_full: Estimate
    delta_gain: Estimate
    delta_gain16: Estimate
    permuted_delta_full: Estimate
    full_minus_permuted: Estimate


def _columns(path, base):
    columns = [{} for _ in range(2 * (1 + len(STRENGTHS)))]
    donors = {}
    with path.open() as rows:
        for row in map(json.loads, rows):
            key = source, uid, condition = row["source"], row["uid"], row["condition"]
            r = row["residual"]
            if (r["guard"], r["smoothing"], tuple(r["strengths"])) != (GUARD, SMOOTHING, STRENGTHS):
                raise ValueError(f"Different intervention settings for {key}")
            bank = max(0, row["prompt_tokens"] - 1 - GUARD)
            delta = np.asarray(r["delta_bits"])
            slope = np.asarray(r["slope_bits"])
            if delta.shape != (2, len(STRENGTHS)) or slope.shape != (2,) or bank != r["bank"]:
                raise ValueError(f"Invalid residual layout for {key}")
            values = np.column_stack((slope, delta)).ravel()
            if not np.isfinite(values).all() or (base[key].bits + delta < 0).any():
                raise ValueError(f"Invalid residual losses for {key}")
            if bank:
                donor = r["donor"]
                if not donor or donor == uid:
                    raise ValueError(f"Missing independent donor for {key}")
                donors[key] = source, donor, condition
            elif r["donor"] is not None or values.any():
                raise ValueError(f"Correction applied without eligible history for {key}")
            for column, value in zip(columns, values, strict=True):
                column[key] = replace(base[key], bits=value)
    if not donors or set(donors.values()) != donors.keys():
        raise ValueError("Expected a same-source, same-window permutation of eligible documents")
    return columns


def compare(scores: Path, corpus: Path, *, per_source: int = 0) -> list[Result]:
    """Pair documents within sources and average book and code BPB equally, conditional on donor assignments."""
    base = read_scores(scores)
    sources = sorted({s.source for s in base.values()})
    caps = {s.condition for s in base.values()} - {"full"}
    if not {"4k", "16k"} <= caps <= set(CAPS):
        raise ValueError("Expected 4k, 16k, optional 32k and full")
    _check_corpus(corpus, base, sorted(caps), sources, per_source)
    columns = _columns(scores, base)
    samples = {}
    for source in sources:
        draws = {}
        for cap in sorted(caps):
            rows = [v for k, v in sorted(base.items()) if k[0] == source and k[2] == cap]
            if len(rows) != sum(s.source == source and s.condition == "full" for s in base.values()):
                raise ValueError(f"Missing {cap} control for {source}")
            paired = _draws(rows, [base, *columns], RESAMPLES, SEED)["micro"]
            short, full = paired.reshape(len(paired), 1 + len(columns), 2).transpose(2, 0, 1)
            draws[cap] = short
            draws["full"] = full
        samples[source] = draws
    if {"book", "code"} <= set(sources):
        samples["book_code"] = {cap: (samples["book"][cap] + samples["code"][cap]) / 2 for cap in (*caps, "full")}
    results = []
    for source, sample in samples.items():
        native = sample["full"][:, 0]
        gain = sample["4k"][:, 0] - native
        # Column zero is native. Each following group is slope and four deltas, own then permuted.
        slope = _estimate(sample["full"][:, 1])
        for i, strength in enumerate(STRENGTHS, start=2):
            full = sample["full"][:, i]
            permuted = sample["full"][:, i + 1 + len(STRENGTHS)]
            short = sample["4k"][:, i]
            middle = sample["16k"][:, i]
            results.append(
                Result(
                    source,
                    strength,
                    _estimate(native + full),
                    _estimate(gain + short - full),
                    slope,
                    _estimate(short),
                    _estimate(middle),
                    _estimate(sample["32k"][:, i]) if "32k" in caps else None,
                    _estimate(full),
                    _estimate(short - full),
                    _estimate(middle - full),
                    _estimate(permuted),
                    _estimate(full - permuted),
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
