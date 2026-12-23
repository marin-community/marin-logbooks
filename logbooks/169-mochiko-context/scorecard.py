# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Retrospective MAE of natural 16K gain forecasts, in BPB.

    uv run python -m logbooks.169-mochiko-context.scorecard \
      --root scratch/scores --corpus swap16-marin.jsonl.gz

Supply original and exchanged scores for the five parents and the 8, 32,
128 and 256 saves of both pilots per width. Compare d1536 and d2048 at
1x and 16x with equal weight per width, mix and horizon. Methods that use
the target's 128 save appear only in the separate 256-update table.

Two retrospective baselines use A + (G32 - A) sqrt(32 / t). Estimate A
from the small widths' 256-update gains, averaging all six for common_asymptote
or the three matching the target's weight for mixture_asymptote.

Each draw fits the original grids on d512 through d1024, then evaluates the
same runs and documents across all methods. Resample entire prefix-exchange
blocks within domain, conditional on this donor assignment and training seed.
Intervals omit variation across training runs and future widths. Negative
MAE differences favor the row method. The eight forecasts share four runs.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import component_forecast as component
from . import scaling
from .analysis import Estimate, _estimate
from .dose import extrapolate
from .forecast import linear_weights
from .scaling import SMALL, UPDATES, WEIGHTS

HORIZONS = (128, 256)


@dataclass(frozen=True)
class Result:
    horizons: tuple[int, ...]
    forecasts: int
    method: str
    mae: Estimate
    minus_carry_32: Estimate
    minus_carry_width: Estimate
    minus_recovery_after_32: Estimate
    minus_common_asymptote: Estimate
    minus_carry_128: Estimate | None


def _gain(components: np.ndarray) -> np.ndarray:
    return components[..., 0] - components[..., 1]


def _errors(parents: np.ndarray, grid: np.ndarray) -> dict[int, dict[str, list[np.ndarray]]]:
    # grid axes are draw, width, mix, update, (benefit, distractor cost).
    n = len(SMALL)
    gain = _gain(grid)
    width = scaling.fit_curve(SMALL, _gain(parents[:, :n]), gain[:, :n])
    parts = component.fit_curve(parents[:, :n], grid[:, :n])
    by_mix = gain[:, :n, :, UPDATES.index(256)].mean(axis=1)
    common = by_mix.mean(axis=1)
    anchor = UPDATES.index(32)
    errors: dict[int, dict[str, list[np.ndarray]]] = {step: defaultdict(list) for step in HORIZONS}
    for i, size in enumerate(component.TARGETS, start=n):
        blind = scaling.predict(width, size, _gain(parents[:, i : i + 1]))
        calibrated = scaling.predict(width, size, gain[:, i, :, anchor], start=32)
        weights = linear_weights(list(SMALL), size)
        for j, mix in enumerate(WEIGHTS):
            trial = gain[:, i, j]
            for step in HORIZONS:
                k = UPDATES.index(step)
                remaining = np.sqrt(32 / step)
                predictions = {
                    "carry_32": trial[:, anchor],
                    "carry_width": gain[:, n - 1, j, k],
                    "log_size": gain[:, :n, j, k] @ weights,
                    "common_asymptote": common + (trial[:, anchor] - common) * remaining,
                    "mixture_asymptote": by_mix[:, j] + (trial[:, anchor] - by_mix[:, j]) * remaining,
                    "recovery": blind[:, j, k],
                    "recovery_after_32": calibrated[:, j, k],
                    "component": _gain(component.predict(parts, parents[:, i], mix, 0, step)),
                    "component_after_32": _gain(component.predict(parts, grid[:, i, j, anchor], mix, 32, step)),
                }
                if step == 256:
                    budget = extrapolate(list(UPDATES[:k]), step, trial[:, :k])
                    predictions.update(carry_128=budget["last"], inverse_root=budget["power-0.5"])
                for method, prediction in predictions.items():
                    errors[step][method].append(abs(prediction - trial[:, k]))
    return errors


def scorecard(root: Path, corpus: Path) -> list[Result]:
    """Evaluate all four trials together using the Marin prefix-exchange panel."""
    sizes = (*SMALL, *component.TARGETS)
    pairs = [(scaling.parent_file(root, size), root / f"cg169-s16-{size}-4q148-a.jsonl") for size in sizes]
    for size in sizes:
        for mix in WEIGHTS:
            pairs.extend(component._pilots(root, size, mix, UPDATES))
    draws = component._draws(corpus, pairs)
    grid = draws[:, len(sizes) :].reshape(len(draws), len(sizes), len(WEIGHTS), len(UPDATES), 2)
    errors = _errors(draws[:, : len(sizes)], grid)
    rows = []
    for horizons in (HORIZONS, (128,), (256,)):
        mae = {method: np.mean([errors[t][method] for t in horizons], axis=(0, 1)) for method in errors[horizons[0]]}
        for method, values in mae.items():
            rows.append(
                Result(
                    horizons=horizons,
                    forecasts=len(horizons) * len(component.TARGETS) * len(WEIGHTS),
                    method=method,
                    mae=_estimate(values),
                    minus_carry_32=_estimate(values - mae["carry_32"]),
                    minus_carry_width=_estimate(values - mae["carry_width"]),
                    minus_recovery_after_32=_estimate(values - mae["recovery_after_32"]),
                    minus_common_asymptote=_estimate(values - mae["common_asymptote"]),
                    minus_carry_128=_estimate(values - mae["carry_128"]) if "carry_128" in mae else None,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True, help="Marin 16K exchange panel")
    parser.add_argument("--json", action="store_true", help="Emit JSON lines with all paired comparisons")
    args = parser.parse_args()
    rows = scorecard(args.root, args.corpus)
    if args.json:
        for row in rows:
            print(json.dumps(asdict(row), allow_nan=False))
        return
    print("| Updates | Forecasts | Method | MAE [95%] | MAE difference vs recovery_after_32 [95%] |")
    print("|---|---:|---|---:|---:|")
    for row in rows:
        steps = ", ".join(map(str, row.horizons))
        a, d = row.mae, row.minus_recovery_after_32
        print(
            f"| {steps} | {row.forecasts} | {row.method} | {a.value:.6f} [{a.low:.6f}, {a.high:.6f}] "
            f"| {d.value:+.6f} [{d.low:+.6f}, {d.high:+.6f}] |"
        )


if __name__ == "__main__":
    main()
