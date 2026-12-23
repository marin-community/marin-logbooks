# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Historical error envelopes for one or two doublings of the native 65K pilots.

    uv run python -m logbooks.169-mochiko-context.forecast_bands \
        --root scratch/scores --corpus PANEL --design pair replay
    uv run python -m logbooks.169-mochiko-context.forecast_bands \
        --root scratch/scores --corpus PANEL --design growing forecast d2048 512 1024

Forecast reads the recipient only to the origin. Add --verify after freezing
the forecast. Increment and blend assume the nearest smaller donor is already
complete to the requested budget. Hold uses exactly the same test folds.
The 16x growing arm omits d1536 and has a verified d2048 continuation.

For each smaller target width take its latest same-horizon forecast ending by
the origin. For each method and metric separately, use the worst absolute error
across these widths and their arms as the symmetric half-width. The two-point
8/32 inverse-root line supplies the early 32 to 128 blend. Later lines fit all
prefix saves on the budget_scorecard grid. Gain is 4K minus full BPB, averaging
the byte-pooled book and code losses equally.

These are retrospective stress ranges. Widths share donors and documents,
arms share parents and the two one-doubling folds reuse widths. Report misses
by width, horizon and origin. There is no nominal coverage probability.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from .analysis import attention_settings, matched_draws
from .budget_scorecard import EARLY, PILOTS, TARGETS
from .dose import extrapolate
from .exposure import _weight
from .forecast import ACTIVE
from .forecast_risk import CONTINUATIONS
from .forecast_risk import DESIGNS as RISK_DESIGNS
from .horizon import _chain, _checkpoint
from .train import D2048_65K_NAME

METRICS = ("short", "full", "gain")
INTERVALS = ((128, 256), (256, 512), (128, 512))
DESIGNS = RISK_DESIGNS | {"growing": ("16g",)}
PARENTS = CONTINUATIONS | {D2048_65K_NAME.rsplit("/", 1)[1]: PILOTS["d2048", "16g"]}
# One row per arm, columns in METRICS order.
type Curve = dict[int, np.ndarray]


@dataclass(frozen=True)
class Calibration:
    width: str
    donor: str
    origin: int
    target: int
    worst_absolute_error: dict[str, float]


@dataclass(frozen=True)
class Band:
    low: float
    forecast: float
    high: float
    actual: float | None


@dataclass(frozen=True)
class Report:
    width: str
    donor: str
    origin: int
    target: int
    doublings: int
    method: str
    calibration: list[Calibration]
    half_width: dict[str, float]
    by_arm: dict[str, dict[str, Band]]
    all_arms_inside: dict[str, bool] | None


def _widths(design: str) -> list[str]:
    return [s for s in sorted(ACTIVE, key=ACTIVE.__getitem__) if all((s, arm) in PILOTS for arm in DESIGNS[design])]


def paired_curves(
    root: Path,
    corpus: Path,
    limits: dict[str, int],
    arms: tuple[str, ...],
    *,
    pilot_ids: dict[tuple[str, str], str] | None = None,
) -> dict[str, Curve]:
    """Load observed and jointly resampled 65K trajectories, with shape [draw, arm, metric]."""
    # The all-width scorecard scans every trajectory. Open only these prefixes
    # so a sealed recipient or larger rung can coexist with its calibration data.
    pilots = PILOTS if pilot_ids is None else pilot_ids
    files = {}
    for size, end in limits.items():
        steps = [t for t in (*EARLY, *TARGETS) if t <= end]
        for arm in arms:
            tag = {"4": "4f", "4g": "4fg"}.get(arm, arm) if size == "d512" else arm
            paths = [root / f"cg169-p65-{size}-65x{tag}-u{t}-a.jsonl" for t in steps]
            if _checkpoint(paths[0]).name != pilots[size, arm]:
                raise ValueError(f"Unexpected primary trajectory for {size} {arm}")
            run = _chain(paths, steps, PARENTS)
            settings = dict(stage="ctx65k")
            if arm.endswith("g"):
                settings.update(qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1.0)
            if run.attention != attention_settings(settings):
                raise ValueError(f"Unexpected inference settings for {size} {arm}")
            files.update({(size, arm, t): path for t, path in zip(steps, paths, strict=True)})
    samples = matched_draws(list(files.values()), corpus, ("book", "code"))
    pooled = (samples["book"] + samples["code"]) / 2
    short, full = pooled[..., 0], pooled[..., 1]
    values = dict(zip(files, np.stack((short, full, short - full), axis=-1).swapaxes(0, 1), strict=True))
    return {
        size: {t: np.stack([values[size, arm, t] for arm in arms], axis=1) for t in (*EARLY, *TARGETS) if t <= end}
        for size, end in limits.items()
    }


def _curves(root: Path, corpus: Path, limits: dict[str, int], arms: tuple[str, ...]) -> dict[str, Curve]:
    # Document draws cannot provide extra training trajectories for the historical error range.
    sampled = paired_curves(root, corpus, limits, arms)
    return {size: {t: rows[0] for t, rows in curve.items()} for size, curve in sampled.items()}


def _predict(run: Curve, donor: Curve, origin: int, target: int) -> dict[str, np.ndarray]:
    hold = run[origin]
    increment = hold + (donor[target] - donor[origin])
    steps = sorted(t for t in run if t <= origin)
    if len(steps) == 2:
        root = hold + _weight(steps[0], origin, target) * (hold - run[steps[0]])
    else:
        prefix = np.stack([run[t] for t in steps], axis=-1)
        root = extrapolate(steps, target, prefix.reshape(-1, len(steps)))["power-0.5"].reshape(hold.shape)
    return {"hold": hold, "increment": increment, "blend": (increment + root) / 2}


def _bands(
    curves: dict[str, Curve], arms: tuple[str, ...], width: str, origin: int, target: int, *, verify: bool
) -> list[Report]:
    widths = list(curves)
    smaller = widths[: widths.index(width)]
    donor = smaller[-1]
    ratio = target // origin
    forecasts = _predict(curves[width], curves[donor], origin, target)
    history = {name: [] for name in forecasts}
    for source, size in pairwise(smaller):
        end = min(origin, max(curves[source]), max(curves[size]))
        start = end // ratio
        for name, point in _predict(curves[size], curves[source], start, end).items():
            errors = abs(point - curves[size][end]).max(axis=0)
            worst = dict(zip(METRICS, errors.tolist(), strict=True))
            history[name].append(Calibration(size, source, start, end, worst))

    reports = []
    for name, predictions in forecasts.items():
        prior = history[name]
        radius = {k: max(c.worst_absolute_error[k] for c in prior) for k in METRICS}
        bounds = {}
        for i, arm in enumerate(arms):
            bounds[arm] = {}
            for j, metric in enumerate(METRICS):
                center = float(predictions[i, j])
                actual = float(curves[width][target][i, j]) if verify else None
                bounds[arm][metric] = Band(center - radius[metric], center, center + radius[metric], actual)
        hits = None
        if verify:
            errors = abs(predictions - curves[width][target]).max(axis=0)
            hits = {key: bool(errors[j] <= radius[key]) for j, key in enumerate(METRICS)}
        reports.append(Report(width, donor, origin, target, ratio.bit_length() - 1, name, prior, radius, bounds, hits))
    return reports


def forecast(
    root: Path, corpus: Path, width: str, origin: int, target: int, *, design: str = "pair", verify: bool = False
) -> list[Report]:
    """Construct a single held-width forecast with optional outcome verification."""
    widths = _widths(design)
    if width not in widths[2:] or origin not in (128, 256, 512) or target not in (2 * origin, 4 * origin):
        raise ValueError("Need two smaller rungs and one or two doublings from 128, 256 or 512")
    widths = widths[: widths.index(width) + 1]
    if target > 1024 or (target > 512 and widths[-2] == "d768"):
        raise ValueError("No matched donor trajectory extends to the requested budget")
    limits = {size: origin for size in widths}
    limits["d512"] = 128
    limits[widths[-2]] = target
    if verify:
        limits[width] = target
    arms = DESIGNS[design]
    return _bands(_curves(root, corpus, limits, arms), arms, width, origin, target, verify=verify)


def replay(root: Path, corpus: Path, *, design: str = "pair") -> list[Report]:
    """Check each frozen method on the forecast_risk grid through 512 updates."""
    widths = _widths(design)
    arms = DESIGNS[design]
    limits = {size: 128 if size == "d512" else 512 for size in widths}
    curves = _curves(root, corpus, limits, arms)
    return [
        row
        for width in widths[2:]
        for origin, target in INTERVALS
        for row in _bands(curves, arms, width, origin, target, verify=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--design", choices=DESIGNS, default="pair")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("replay")
    single = modes.add_parser("forecast")
    single.add_argument("width", choices=ACTIVE)
    single.add_argument("origin", type=int)
    single.add_argument("target", type=int)
    single.add_argument("--verify", action="store_true")
    args = vars(parser.parse_args())
    run = replay if args.pop("mode") == "replay" else forecast
    for row in run(**args):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
