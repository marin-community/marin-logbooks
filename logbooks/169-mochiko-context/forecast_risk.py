# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Replay 65K method choice out of sample by target width and budget.

    uv run python -m logbooks.169-mochiko-context.forecast_risk \
        --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz

Default to 4x across the full ladder. Use --design pair for 4x and 16x,
or --design factorial for all four arms without d1536. Use --through 256
if 512 is incomplete. Follow budget_scorecard's d512 4f/4fg convention.

The smallest donor is d512. Its change at 64 to 128 enables the first
calibration forecast on d768. For each larger width choose one rule for all
its arms using only earlier, smaller-width forecasts of one doubling that
ended by the current origin. The donor increment itself always requires a
completed smaller trajectory at the forecast horizon. Blend averages that
increment forecast and inverse root. Shrink averages those two and hold.
Ties follow method order. Prior MAE is the selector's apparent training loss.

Primary risk is the mean absolute BPB error on 128 to 256 and 256 to 512.
Report 128 to 512 separately as a longer-horizon stress test. Give equal
weight to target widths, then intervals within width and arms within interval.
Pool bytes by domain and average books and code before taking errors.
Each "minus" entry subtracts the indicated earlier method's MAE on the
same draws. Negative values favor the enclosing method.

Joint document resampling repeats selection on each draw. Intervals describe
panel sensitivity conditional on the observed runs. Widths share donors.
Delete each test width from every role, rebuilding donors and choices, to
show sensitivity to trajectory composition. Two or three test widths cannot
establish predictive coverage on new runs. All results are retrospective.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, matched_draws
from .budget_scorecard import ARMS, EARLY, PARENTS, PILOTS, _paths
from .dose import extrapolate
from .schedule_end import ENDPOINTS

DESIGNS = {"standard": ("4",), "pair": ("4", "16"), "factorial": ARMS}
METHODS = ("hold", "increment", "inverse_root", "blend", "shrink")
STEPS = (*EARLY, 128, 256, 512)
_CHILD = {parent: child for child, parent in PARENTS.items()}
CONTINUATIONS = (
    PARENTS
    | {ENDPOINTS["d768", arm]: _CHILD.get(PILOTS["d768", arm], PILOTS["d768", arm]) for arm in ARMS}
    | {
        "cg169-d1536-65k-x4-1024-n4cp1-from128-21875b89": PILOTS["d1536", "4"],
        "cg169-d1536-65k-x16-1024-n4cp1-from128-4e41a03b": PILOTS["d1536", "16"],
    }
)

# Each width maps update counts to [observed + paired draws, arms].
type Trajectory = dict[int, np.ndarray]


@dataclass(frozen=True)
class Fold:
    width: str
    donor: str
    origin: int
    target: int
    selected: str
    prior_mae: float
    selection_fraction: dict[str, float]
    test_mae: dict[str, float]


@dataclass(frozen=True)
class Risk:
    mae: Estimate
    minus: dict[str, Estimate]
    delete_width_mae: dict[str, float]


@dataclass(frozen=True)
class Report:
    metric: str
    arms: tuple[str, ...]
    doublings: int
    folds: list[Fold]
    methods: dict[str, Risk]


def _errors(run: Trajectory, donor: Trajectory, origin: int, target: int) -> np.ndarray:
    updates = [t for t in STEPS if t <= origin]
    prefix = np.stack([run[t] for t in updates], axis=-1)
    hold = run[origin]
    root = extrapolate(updates, target, prefix.reshape(-1, len(updates)))["power-0.5"].reshape(hold.shape)
    increment = hold + (donor[target] - donor[origin])
    blend = (increment + root) / 2
    predictions = np.stack((hold, increment, root, blend, (hold + 2 * blend) / 3), axis=-1)
    return np.mean(abs(predictions - run[target][..., None]), axis=1)


def _replay(curves: dict[str, Trajectory], doublings: int) -> tuple[list[Fold], np.ndarray]:
    # Each earlier width contributes one mean over its eligible prior intervals.
    history = []
    folds = []
    losses = []
    for smaller, size in pairwise(curves):
        donor, run = curves[smaller], curves[size]
        backtests = {end: _errors(run, donor, end // 2, end) for end in (128, 256, 512) if end in donor and end in run}
        for target in (256, 512):
            origin = target // 2**doublings
            if origin < 128 or target not in backtests:
                continue
            prior = np.mean(
                [np.mean([v for end, v in group.items() if end <= origin], axis=0) for group in history], axis=0
            )
            choice = np.argmin(prior, axis=1)
            test = backtests[target] if doublings == 1 else _errors(run, donor, origin, target)
            selected = test[np.arange(len(test)), choice]
            errors = np.column_stack((test, selected))
            losses.append(errors)
            folds.append(
                Fold(
                    size,
                    smaller,
                    origin,
                    target,
                    METHODS[choice[0]],
                    float(prior[0, choice[0]]),
                    {k: float(np.mean(choice[1:] == i)) for i, k in enumerate(METHODS)},
                    dict(zip((*METHODS, "selected"), errors[0].tolist(), strict=True)),
                )
            )
        history.append(backtests)
    # Every test width has the identical grid, enforced by scorecard.
    return folds, np.mean(losses, axis=0)


def scorecard(
    root: Path,
    corpus: Path,
    *,
    design: str = "standard",
    metric: str = "gain",
    through: int = 512,
    resume: dict[str, str] | None = None,
) -> list[Report]:
    """Estimate forward forecast error and repeat after dropping whole target widths."""
    if through not in (256, 512) or design not in DESIGNS:
        raise ValueError("Unknown risk design or horizon")
    parents = CONTINUATIONS | (resume or {})
    if any(parents[k] != p for k, p in CONTINUATIONS.items()):
        raise ValueError("Conflicting continuation parents")
    widths = ("d512", "d768", "d1024", "d2048") if design == "factorial" else ("d512", "d768", "d1024", "d1536", "d2048")
    arms = DESIGNS[design]
    prefix, complete = _paths(root, parents, 128), _paths(root, parents, through)
    files = {}
    for size in widths:
        for arm in arms:
            group = prefix if size == "d512" else complete
            if (size, arm) not in group:
                raise ValueError(f"Incomplete {size} arm {arm} for {design} through {through}")
            files.update({(size, arm, t): p for t, p in group[size, arm].items()})
    samples = matched_draws(list(files.values()), corpus, ("book", "code"))
    pooled = (samples["book"] + samples["code"]) / 2
    short, full = pooled[..., 0], pooled[..., 1]
    values = dict(zip(files, {"gain": short - full, "short": short, "full": full}[metric].T, strict=True))
    curves = {
        size: {
            t: np.column_stack([values[size, arm, t] for arm in arms])
            for t in STEPS
            if t <= (128 if size == "d512" else through)
        }
        for size in widths
    }
    reports = []
    for doublings in (1,) if through == 256 else (1, 2):
        folds, risks = _replay(curves, doublings)
        omitted = {size: _replay({s: c for s, c in curves.items() if s != size}, doublings)[1][0] for size in widths[2:]}
        methods = {}
        for j, name in enumerate((*METHODS, "selected")):
            risk = risks[:, j]
            methods[name] = Risk(
                _estimate(risk),
                {other: _estimate(risk - risks[:, i]) for i, other in enumerate(METHODS[:j])},
                {size: float(row[j]) for size, row in omitted.items()},
            )
        reports.append(Report(metric, arms, doublings, folds, methods))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--design", choices=DESIGNS, default="standard")
    parser.add_argument("--metric", choices=("gain", "short", "full"), default="gain")
    parser.add_argument("--through", choices=(256, 512), type=int, default=512)
    parser.add_argument("--resume", nargs=2, action="append", default=[], metavar=("CHILD", "PARENT"))
    args = vars(parser.parse_args())
    pairs = args.pop("resume")
    if len(dict(pairs)) != len(pairs):
        parser.error("Duplicate continuation ID")
    for row in scorecard(**args, resume=dict(pairs)):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
