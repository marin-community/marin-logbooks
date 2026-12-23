# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Test a fixed change in losses on new documents without recalibrating.

    uv run python -m logbooks.169-mochiko-context.transfer \
        --corpus holdout16.jsonl.gz --sources book code agent \
        --reference after256.jsonl --candidate after2048.jsonl \
        --forecast -0.000180 -0.001351

Use the same targets and the same prompt byte strings in both checkpoints.
Pool bytes within domain and average domains equally. Each document draw is
shared across checkpoints and lengths. Uncertainty conditions on the frozen
point prediction, training runs, and domain selection. Negative excess
absolute error favors the forecast over predicting zero change.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import NATURAL, Estimate, _estimate, matched_draws


@dataclass(frozen=True)
class Comparison:
    metric: str
    reference: float
    candidate: float
    change: Estimate
    forecast: float | None
    excess_absolute_error: Estimate | None


def contrasts(draws: np.ndarray, forecast: tuple[float, float] | None) -> list[Comparison]:
    """Compare candidate minus reference on paired draws of short and full BPB."""
    short, full = draws.transpose(2, 0, 1)
    changes = None
    if forecast is not None:
        recent, long = forecast
        changes = {"short": recent, "full": long, "gain": recent - long}
    results = []
    for name, values in (("short", short), ("full", full), ("gain", short - full)):
        before, after = values.T
        delta = after - before
        prediction = None if changes is None else changes[name]
        excess = None if prediction is None else _estimate(abs(prediction - delta) - abs(delta))
        results.append(Comparison(name, float(before[0]), float(after[0]), _estimate(delta), prediction, excess))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--sources", choices=NATURAL, nargs="+", required=True)
    parser.add_argument("--recent", default="4k")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--forecast", type=float, nargs=2, metavar=("SHORT_CHANGE", "FULL_CHANGE"))
    args = parser.parse_args()
    if len(set(args.sources)) != len(args.sources):
        parser.error("Choose each domain once")
    samples = matched_draws([args.reference, args.candidate], args.corpus, args.sources, args.recent)
    aggregate = np.mean([samples[name] for name in args.sources], axis=0)
    change = None if args.forecast is None else (args.forecast[0], args.forecast[1])
    for row in contrasts(aggregate, change):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
