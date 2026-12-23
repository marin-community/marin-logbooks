# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extrapolate a matched-sequence learning curve to an unobserved extension budget."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import ATTENTION_FIELDS, SOURCES, Estimate, _estimate, matched_draws


@dataclass(frozen=True)
class DosePrediction:
    domain: str
    metric: str
    model: str
    updates: list[int]
    observed: list[float]
    target_update: int
    forecast: Estimate
    actual: float | None
    error: Estimate | None


def extrapolate(updates: list[int], target: int, values: np.ndarray, exponent: float = 0.5) -> dict[str, np.ndarray]:
    """Project each bootstrap draw using the same three functions of training budget."""
    steps = np.array([*updates, target], dtype=float)
    if len(updates) < 3 or steps[0] <= 0 or not np.all(np.diff(steps) > 0):
        raise ValueError("Need three or more increasing positive budgets below the target")
    if values.shape[1] != len(updates):
        raise ValueError("Every calibration checkpoint needs an observed budget")
    fits = {"last": values[:, -1]}
    for name, x in [(f"power-{exponent:g}", steps**-exponent), ("log", np.log(steps))]:
        dx = x[:-1] - x[:-1].mean()
        weights = 1 / len(dx) + dx * ((x[-1] - x[:-1].mean()) / (dx @ dx))
        fits[name] = values @ weights
    return fits


def check_run(paths: list[Path], steps: list[int]) -> None:
    """Verify the same run and inference parameters and infer the common handoff step."""
    identities = set()
    for path, step in zip(paths, steps, strict=True):
        with path.open() as f:
            row = json.loads(next(f))
        run, suffix = row["checkpoint"].rsplit("/step-", 1)
        settings = tuple(row.get(k) for k in ATTENTION_FIELDS)
        identities.add((row["size"], run, int(suffix) - step, settings))
    if len(identities) != 1:
        raise ValueError("Checkpoints came from different runs, settings, or extension starts")


def fit(
    paths: list[Path],
    corpus: Path,
    updates: list[int],
    target: int,
    *,
    verification: Path | None = None,
    sources: tuple[str, ...] = SOURCES,
    exponent: float = 0.5,
) -> list[DosePrediction]:
    """Use shared documents to estimate both forecast uncertainty and out-of-sample error."""
    if not np.isfinite(exponent) or exponent <= 0:
        raise ValueError("Power exponent must be positive and finite")
    files = [*paths, verification] if verification else paths
    check_run(files, [*updates, target] if verification else updates)
    predictions = []
    for domain, draws in matched_draws(files, corpus, sources).items():
        short, full = draws[:, :, 0], draws[:, :, 1]
        for metric, values in [("gain", short - full), ("short", short), ("full", full)]:
            actual = values[:, -1] if verification else None
            calibration = values[:, : len(updates)]
            for model, estimate in extrapolate(updates, target, calibration, exponent).items():
                predictions.append(
                    DosePrediction(
                        domain,
                        metric,
                        model,
                        updates,
                        calibration[0].tolist(),
                        target,
                        _estimate(estimate),
                        float(actual[0]) if actual is not None else None,
                        _estimate(estimate - actual) if actual is not None else None,
                    )
                )
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--updates", type=int, nargs="+", required=True)
    parser.add_argument("--paths", type=Path, nargs="+", required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--verification", type=Path)
    parser.add_argument("--sources", nargs="+", default=SOURCES)
    parser.add_argument("--exponent", type=float, default=0.5)
    for row in fit(**vars(parser.parse_args())):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
