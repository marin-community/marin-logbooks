# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Replay fourth-point forecasts on the staged 65K book and code pilots.

    uv run python -m logbooks.169-mochiko-context.triple_forecast \
        --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz

Updates use rolling triples on the grid 8/32/64/128/256/512/1024. Width
predicts d2048 from d768, d1024 and d1536 at one budget with raw D. Active
uses active non-embedding parameters instead. Each fits an intercept and
slope against x, log(x) or 1/sqrt(x). Hold carries the third value.

Transfer adds the three smaller runs' mean change to d2048 at 128 or 256.
Compare with holding d2048 there, local three-save fits through that origin
and direct width predictions at 512. Each comparison uses the same trials.

Pool bytes within domain and average books and code before taking absolute
errors. Contrasts subtract the same-width 4x standard. At d1536 growing
uses CP4 and standard CP1. Pass --matched-cp4 to use CP4 for both d1536
standard runs through 512. The d2048 parent has a shorter 16K extension.
The optional d512 update replay uses the 4f/4fg pair and omits contrasts
with different parents. Null updates pools all eligible trials. Intervals
pair documents across every forecast and condition on the observed runs.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, matched_draws
from .budget_scorecard import ARMS, EARLY, PILOTS
from .dose import extrapolate
from .forecast import ACTIVE
from .forecast_bands import PARENTS
from .horizon import _chain, _checkpoint

SIZES = ("d768", "d1024", "d1536", "d2048")
COMMON_STEPS = (*EARLY, 128, 256, 512)
STEPS = (*COMMON_STEPS, 1024)
METRICS = ("gain", "full", "4k")
RUNS = PILOTS | {
    ("d1536", "4g"): "cg169-d1536-65k-x4-512-growing-n4cp4-6c1067e3",
    ("d1536", "16g"): "cg169-d1536-65k-x16-512-growing-n4cp4-3939bd67",
}
CP4_RUNS = {
    ("d1536", "4"): "cg169-d1536-65k-x4-512-n4cp4-3b448820",
    ("d1536", "16"): "cg169-d1536-65k-x16-512-n4cp4-7ad5d3af",
}
RESUMES = PARENTS | {"cg169-d2048-65k-x4-2048-p2048-gb200-from512-76afebe7": RUNS["d2048", "4"]}
type Curves = dict[tuple[str, str, int], np.ndarray]


@dataclass(frozen=True)
class Trial:
    size: str
    arm: str
    updates: int
    actual: np.ndarray
    predictions: dict[str, np.ndarray]


@dataclass(frozen=True)
class Comparison:
    mae: Estimate
    minus_hold: Estimate
    minus_transfer: Estimate | None


@dataclass(frozen=True)
class Result:
    axis: str
    updates: int | None
    quantity: str
    metric: str
    trials: int
    methods: dict[str, Comparison]


def _load(
    root: Path, corpus: Path, include_d512: bool, *, matched_cp4: bool = False, required_steps: tuple[int, ...] = ()
) -> Curves:
    files = {}
    sizes = ("d512", *SIZES) if include_d512 else SIZES
    for size in sizes:
        steps = COMMON_STEPS if matched_cp4 and size == "d1536" else required_steps or STEPS
        for arm in ARMS:
            tag = {"4": "4f", "4g": "4fg"}.get(arm, arm) if size == "d512" else arm
            replacement = CP4_RUNS.get((size, arm)) if matched_cp4 else None
            if replacement:
                tag = f"{arm}cp4"
            paths = {t: root / f"cg169-p65-{size}-65x{tag}-u{t}-a.jsonl" for t in steps}
            saved = paths if required_steps or replacement else {t: path for t, path in paths.items() if path.is_file()}
            if not saved:
                continue
            if _checkpoint(next(iter(saved.values()))).name != (replacement or RUNS[size, arm]):
                raise ValueError(f"Unexpected primary pilot for {size} {tag}")
            run = _chain(list(saved.values()), list(saved), RESUMES)
            scale = (1.48, 16384, 0.2, 1.0) if arm.endswith("g") else (None,) * 4
            if run.attention != ("ctx65k", *scale, 0.0, 0.0, None):
                raise ValueError(f"Unexpected inference settings for {size} {arm}")
            files.update({(size, arm, t): path for t, path in saved.items()})

    if not files:
        raise ValueError("No staged 65K pilots")
    samples = matched_draws(list(files.values()), corpus, ("book", "code"))
    short, full = ((samples["book"] + samples["code"]) / 2).transpose(2, 1, 0)
    return dict(zip(files, np.stack([short - full, full, short], axis=-1), strict=True))


def _fit(grid: tuple[int, ...], observations: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Predict the fourth point by OLS on three observations for each metric and draw."""
    values = np.stack(observations, axis=-1)
    shape = observations[-1].shape
    fits = extrapolate(list(grid[:3]), grid[3], values.reshape(-1, 3))
    # Linear-x OLS with an intercept, using the same three draws as the transformed fits.
    x = np.array(grid[:3], dtype=float)
    dx = x - x.mean()
    weights = 1 / 3 + dx * (grid[3] - x.mean()) / (dx @ dx)
    return {
        "hold": observations[-1],
        "linear": values @ weights,
        "inverse_root": fits["power-0.5"].reshape(shape),
        "log": fits["log"].reshape(shape),
    }


def _trials(curves: Curves) -> dict[str, list[Trial]]:
    groups = defaultdict(list)
    width = tuple(int(s[1:]) for s in SIZES)
    active = tuple(round(ACTIVE[s] * 1_000_000) for s in SIZES)
    for (size, arm, t), actual in curves.items():
        i = STEPS.index(t)
        grid = STEPS[i - 3 : i + 1]
        if i >= 3 and all((size, arm, u) in curves for u in grid):
            prefix = [curves[size, arm, u] for u in grid[:3]]
            groups["updates"].append(Trial(size, arm, t, actual, _fit(grid, prefix)))
        if size != "d2048" or any((s, arm, t) not in curves for s in SIZES[:3]):
            continue

        donors = [curves[s, arm, t] for s in SIZES[:3]]
        direct = _fit(width, donors)
        groups["width"].append(Trial(size, arm, t, actual, direct))
        groups["active"].append(Trial(size, arm, t, actual, _fit(active, donors)))
        if t != 512:
            continue
        for origin in (128, 256):
            end = STEPS.index(origin) + 1
            local = STEPS[end - 3 : end]
            if any((s, arm, origin) not in curves for s in SIZES) or any((size, arm, u) not in curves for u in local):
                continue
            change = np.mean([curves[s, arm, t] - curves[s, arm, origin] for s in SIZES[:3]], axis=0)
            fits = _fit((*local, t), [curves[size, arm, u] for u in local])
            fits["transfer"] = fits["hold"] + change
            fits.update({f"width_{key}": y for key, y in direct.items()})
            groups[f"transfer_{origin}"].append(Trial(size, arm, t, actual, fits))
    return groups


def scorecard(root: Path, corpus: Path, *, include_d512: bool = False, matched_cp4: bool = False) -> list[Result]:
    """Measure mean absolute error and paired differences on complete fourth-point trials."""
    levels = _load(root, corpus, include_d512, matched_cp4=matched_cp4)
    contrasts = {
        (size, arm, t): y - levels[size, "4", t]
        for (size, arm, t), y in levels.items()
        if arm != "4" and (size, "4", t) in levels and (size != "d512" or arm == "4g")
    }
    results = []
    for quantity, curves in (("level", levels), ("contrast", contrasts)):
        for axis, trials in _trials(curves).items():
            updates = sorted({r.updates for r in trials})
            for target in [None, *updates]:
                group = [r for r in trials if target is None or r.updates == target]
                mae = {
                    name: np.mean([abs(r.predictions[name] - r.actual) for r in group], axis=0)
                    for name in group[0].predictions
                }
                for j, metric in enumerate(METRICS):
                    methods = {
                        name: Comparison(
                            mae=_estimate(error[:, j]),
                            minus_hold=_estimate(error[:, j] - mae["hold"][:, j]),
                            minus_transfer=_estimate(error[:, j] - mae["transfer"][:, j]) if "transfer" in mae else None,
                        )
                        for name, error in mae.items()
                    }
                    results.append(Result(axis, target, quantity, metric, len(group), methods))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--include-d512", action="store_true")
    parser.add_argument("--matched-cp4", action="store_true")
    args = parser.parse_args()
    layout = {"matched_cp4": True} if args.matched_cp4 else {}
    for row in scorecard(**vars(args)):
        print(json.dumps(asdict(row) | layout, allow_nan=False))


if __name__ == "__main__":
    main()
