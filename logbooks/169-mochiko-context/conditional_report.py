# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired BPB changes for conditional residuals, with the two global-only controls.

Run with --scores SCORES.jsonl --corpus CORPUS.jsonl.gz. Intervals resample
documents within each source, holding the checkpoint and the six settings fixed.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, _check_corpus, _draws, _estimate, read_scores
from .residual_report import CAPS, GUARD, SMOOTHING

TEMPERATURE = 16.0


def add_controls(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--history-guard",
        type=int,
        default=GUARD,
        choices=(0, 4096, GUARD),
        help="Exclude these most recent prompt predictions before freezing the history bank.",
    )
    parser.add_argument(
        "--similarity-scale",
        type=float,
        default=TEMPERATURE,
        choices=(8, TEMPERATURE, 32),
        help="Multiplier for cosine similarity in the conditional count kernel.",
    )


# Each pair is (global log-bias coefficient, conditional log-bias coefficient).
ARMS = {
    "primary": (0.25, 0.25),
    "blend_0125": (0.125, 0.125),
    "conditional_025": (0.0, 0.25),
    "conditional_05": (0.0, 0.5),
    "global_05": (0.5, 0.0),
    "global_025": (0.25, 0.0),
}


@dataclass(frozen=True)
class Result:
    source: str
    arm: str
    full: Estimate
    gain: Estimate
    delta_4k: Estimate
    delta_16k: Estimate
    delta_32k: Estimate | None
    delta_full: Estimate
    delta_gain: Estimate
    delta_gain16: Estimate
    full_minus_global_05: Estimate
    full_minus_global_025: Estimate


def _columns(path: Path, base, guard: int, temperature: float):
    columns = {name: {} for name in ARMS}
    with path.open() as rows:
        for raw in map(json.loads, rows):
            key = raw["source"], raw["uid"], raw["condition"]
            row = raw["conditional"]
            settings = (row["temperature"], row["guard"], row["smoothing"])
            if settings != (temperature, guard, SMOOTHING) or {k: tuple(v) for k, v in row["arms"].items()} != ARMS:
                raise ValueError(f"Different conditional settings for {key}")
            bank = max(0, raw["prompt_tokens"] - 1 - guard)
            if bank != row["bank"] or row["delta_bits"].keys() != ARMS.keys():
                raise ValueError(f"Incorrect history size or incomplete conditional arms for {key}")
            for name, value in row["delta_bits"].items():
                if not np.isfinite(value) or base[key].bits + value < 0 or (not bank and value != 0):
                    raise ValueError(f"Invalid conditional loss for {key}, {name}")
                columns[name][key] = replace(base[key], bits=value)
    return columns


def compare(
    scores: Path, corpus: Path, *, per_source: int = 0, guard: int = GUARD, temperature: float = TEMPERATURE
) -> list[Result]:
    """Pool bytes within each source and average book and code BPB equally."""
    base = read_scores(scores)
    sources = sorted({row.source for row in base.values()})
    caps = {row.condition for row in base.values()} - {"full"}
    if not set(sources) <= set(NATURAL) or not {"4k", "16k"} <= caps <= set(CAPS):
        raise ValueError("Expected natural sources with 4k, 16k, optional 32k and full")
    _check_corpus(corpus, base, sorted(caps), sources, per_source)
    columns = _columns(scores, base, guard, temperature)
    samples = {}
    for source in sources:
        docs = sorted(uid for src, uid, cap in base if src == source and cap == "full")
        draws = {}
        for cap in sorted(caps):
            if any((source, uid, cap) not in base for uid in docs):
                raise ValueError(f"Missing {cap} control for {source}")
            rows = [base[source, uid, cap] for uid in docs]
            # _draws uses the same ordered documents and source seed for all windows and arms.
            paired = _draws(rows, [base, *columns.values()], RESAMPLES, SEED)["micro"]
            draws[cap], draws["full"] = paired[:, ::2], paired[:, 1::2]
        samples[source] = draws
    if {"book", "code"} <= set(sources):
        samples["book_code"] = {cap: (samples["book"][cap] + samples["code"][cap]) / 2 for cap in (*caps, "full")}

    results = []
    indices = {name: i for i, name in enumerate(ARMS, start=1)}
    for source, sample in samples.items():
        native = sample["full"][:, 0]
        gain = sample["4k"][:, 0] - native
        for name, i in indices.items():
            full = sample["full"][:, i]
            short = sample["4k"][:, i]
            middle = sample["16k"][:, i]
            results.append(
                Result(
                    source=source,
                    arm=name,
                    full=_estimate(native + full),
                    gain=_estimate(gain + short - full),
                    delta_4k=_estimate(short),
                    delta_16k=_estimate(middle),
                    delta_32k=_estimate(sample["32k"][:, i]) if "32k" in caps else None,
                    delta_full=_estimate(full),
                    delta_gain=_estimate(short - full),
                    delta_gain16=_estimate(middle - full),
                    full_minus_global_05=_estimate(full - sample["full"][:, indices["global_05"]]),
                    full_minus_global_025=_estimate(full - sample["full"][:, indices["global_025"]]),
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=0)
    add_controls(parser)
    args = parser.parse_args()
    for result in compare(
        args.scores, args.corpus, per_source=args.per_source, guard=args.history_guard, temperature=args.similarity_scale
    ):
        print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
