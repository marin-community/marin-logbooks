# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Joint forecasts of natural 16K context gain by extension budget, width and training mix.

Fit only to the controlled pilots. For each held-out width, pass its measured 4K
parent scored with the *same* QK setting as the extension. A 32-update calibration
is optional. No held-out pilots are read unless explicitly requested.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import NATURAL, Estimate, _estimate, matched_draws
from .dose import check_run
from .forecast import ACTIVE, linear_weights

UPDATES = (8, 32, 128, 256)
WEIGHTS = (1, 16)
SMALL = ("d512", "d768", "d1024")
REFERENCE_WIDTH = "d1024"
TAUS = np.exp2(np.arange(-3, 7.01, 0.25))
EXPONENTS = np.arange(-0.5, 1.01, 0.25)


@dataclass(frozen=True)
class Curve:
    tau: np.ndarray
    exponent: np.ndarray
    plateau: np.ndarray


@dataclass(frozen=True)
class Forecast:
    size: str
    weight: int
    steps: int
    method: str
    prediction: Estimate
    measured: float | None
    error: Estimate | None


def fit_curve(sizes: tuple[str, ...], parent: np.ndarray, observed: np.ndarray) -> Curve:
    """Fit a square-root recovery law by least squares, refitting on every paired draw.

    Parent shape is [draw, width]. Observations add [mix, update]. Both mixes
    share the time constant. Each has its own plateau. At any fixed time
    constant and size exponent the optimal plateaus have a closed-form solution.
    """
    draws = parent.shape[0]
    if observed.shape != (draws, len(sizes), len(WEIGHTS), len(UPDATES)) or parent.shape != observed.shape[:2]:
        raise ValueError("Wrong axes for the controlled pilot grid")
    ratio = np.array([ACTIVE[s] / ACTIVE[REFERENCE_WIDTH] for s in sizes])
    best = np.full(draws, np.inf)
    result = Curve(np.empty(draws), np.empty(draws), np.empty((draws, len(WEIGHTS))))
    for exponent in EXPONENTS:
        for tau in TAUS:
            remaining = (1 + np.array(UPDATES)[None, :] / (tau * ratio[:, None] ** exponent)) ** -0.5
            residual = observed - parent[:, :, None, None] * remaining[None, :, None, :]
            progress = 1 - remaining
            plateau = np.einsum("dwmt,wt->dm", residual, progress) / np.sum(progress**2)
            error = residual - plateau[:, None, :, None] * progress[None, :, None, :]
            loss = np.sum(error**2, axis=(1, 2, 3))
            improve = loss < best
            result.tau[improve], result.exponent[improve] = tau, exponent
            result.plateau[improve] = plateau[improve]
            best[improve] = loss[improve]
    return result


def predict(curve: Curve, target: str, initial: np.ndarray, start: int = 0) -> np.ndarray:
    """Predict the remaining gap from a supplied observation at start updates."""
    tau = curve.tau * (ACTIVE[target] / ACTIVE[REFERENCE_WIDTH]) ** curve.exponent
    remaining = np.sqrt((tau[:, None] + start) / (tau[:, None] + np.array(UPDATES)))
    return curve.plateau[:, :, None] + (initial - curve.plateau)[:, :, None] * remaining[:, None, :]


def parent_file(root: Path, size: str) -> Path:
    suffix = "b" if size == "d1024" else "a"
    path = root / f"cg169-e16-{size}-4q148-{suffix}.jsonl"
    with path.open() as f:
        row = json.loads(next(f))
    if (row["size"], row["stage"], row["qk"], row.get("log_scaling_n_floor")) != (size, "ctx4k", 1.48, None):
        raise ValueError(f"Incorrect handoff settings in {path}")
    return path


def pilot_files(root: Path, size: str, weight: int, updates: tuple[int, ...]) -> list[Path]:
    paths = [root / f"cg169-p16-{size}-16x{weight}-u{step}-a.jsonl" for step in updates]
    check_run(paths, list(updates))
    with paths[0].open() as f:
        row = json.loads(next(f))
    if (row["size"], row["stage"], row["qk"], row.get("log_scaling_n_floor")) != (size, "ctx16k", None, None):
        raise ValueError(f"Incorrect extension settings in {paths[0]}")
    if f"/cg169-{size}-16k-x{weight}-256-" not in row["checkpoint"]:
        raise ValueError(f"Wrong extension recipe in {paths[0]}")
    return paths


def forecast(
    root: Path, corpus: Path, target: str, *, weight: int, calibrated: bool = False, verify: bool = False
) -> tuple[Curve, list[Forecast]]:
    """Score the locked prediction, the previous-width baseline and a per-budget size extrapolation."""
    sizes = tuple(s for s in SMALL if ACTIVE[s] < ACTIVE[target])
    files = [parent_file(root, s) for s in (*sizes, target)]
    for size in sizes:
        for mix in WEIGHTS:
            files.extend(pilot_files(root, size, mix, UPDATES))
    end = len(files)
    if verify or calibrated:
        files.extend(pilot_files(root, target, weight, UPDATES if verify else (32,)))
    samples = matched_draws(files, corpus, NATURAL)["natural"]
    gains = samples[:, :, 0] - samples[:, :, 1]
    n = len(sizes)
    grid = gains[:, n + 1 : end].reshape(len(gains), n, len(WEIGHTS), len(UPDATES))
    curve = fit_curve(sizes, gains[:, :n], grid)
    i = WEIGHTS.index(weight)
    x = grid[:, :, i, :]
    predictions = {
        "recovery": predict(curve, target, gains[:, n : n + 1])[:, i],
        "carry_width": x[:, -1],
        "log_size": np.einsum("dwt,w->dt", x, linear_weights(list(sizes), target)),
    }
    if calibrated:
        k = end + (UPDATES.index(32) if verify else 0)
        seed = gains[:, k : k + 1]
        predictions["recovery_after_32"] = predict(curve, target, seed, 32)[:, i]
        predictions["carry_32"] = np.repeat(seed, len(UPDATES), axis=1)
    results = []
    for j, step in enumerate(UPDATES):
        actual = gains[:, end + j] if verify else None
        for method, values in predictions.items():
            if step <= 32 and method in ("recovery_after_32", "carry_32"):
                continue
            y = values[:, j]
            results.append(
                Forecast(
                    target,
                    weight,
                    step,
                    method,
                    _estimate(y),
                    float(actual[0]) if actual is not None else None,
                    _estimate(y - actual) if actual is not None else None,
                )
            )
    return curve, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Directory containing score files with the published job IDs"
    )
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--target", choices=("d1024", "d1536", "d2048"), required=True)
    parser.add_argument("--weight", type=int, choices=WEIGHTS, required=True)
    parser.add_argument("--calibrated", action="store_true", help="Allow the target's 32-step measurement")
    parser.add_argument("--verify", action="store_true", help="Read all held-out outcomes to measure errors")
    curve, results = forecast(**vars(parser.parse_args()))
    print(json.dumps({"tau": curve.tau[0], "exponent": curve.exponent[0], "plateau": curve.plateau[0].tolist()}))
    for row in results:
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
