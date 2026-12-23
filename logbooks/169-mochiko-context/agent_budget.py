# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast SWE-PreTrain public dev tool argument BPB on a single 65K trajectory.

    uv run python -m logbooks.169-mochiko-context.agent_budget \
        --series U128 U256 --updates 128 256 --target 512 \
        --donor SMALLER_U256 SMALLER_U512 --verify U512

Omit --verify for a blind forecast. Use --resume CHILD_ID PARENT_ID for each
transition, including donor transitions. Start the target series on its
original pilot. The two donor checkpoints may begin on a resumed segment.
For --updates 128 --target 256 --donor SMALLER_U128 SMALLER_U256, compare
only the transferred increment and holding. A single point gives no slope.

The separate 17:34 UTC forecast uses --series DIRECT128 DIRECT256 DIRECT512
--updates 128 256 512 --target 1024 --staged-donor STAGED512 STAGED1024.
This pins the d2048 runs and their continuation internally. The method
staged_increment transfers growth under earlier inference to the direct
run under training attention. The two recipes differ in prior 16K training.

Gain is recent minus 65K BPB on all arguments. Use --condition 16k for the
secondary view and --start 16384 to restrict to calls starting after 16K in
both tokenizations. All estimates pool bytes within each joint repository
draw. Errors are forecast minus observed. Negative absolute error differences
favor the model over holding. Intervals condition on these trained runs.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .agent_report import paired_repositories, read
from .analysis import Estimate, _estimate, attention_settings
from .budget_scorecard import PILOTS
from .dose import extrapolate
from .forecast import ACTIVE
from .horizon import Checkpoint, _chain, _checkpoint
from .train import D2048_65K_NAME

DIRECT = "cg169-d2048-65k-x16-2048-direct4k-growing-gb200-b696bd7f"


@dataclass(frozen=True)
class Curve:
    size: str
    series: str
    donor: str | None
    condition: str
    cohort: dict[str, int]
    metric: str
    observed: dict[int, Estimate]
    target: int
    forecast: dict[str, Estimate]
    forecast_change: dict[str, Estimate]
    actual: Estimate | None
    actual_change: Estimate | None
    error: dict[str, Estimate] | None
    absolute_error_minus_last: dict[str, Estimate] | None


def _check_donor(donor: tuple[Path, Path], run: Checkpoint, last: int, target: int, parents: dict[str, str]) -> None:
    # Only the increment is transferred. Its first save can already be on a continuation.
    a, b = map(_checkpoint, donor)
    if (a.update, b.update) != (last, target) or ACTIVE[a.size] >= ACTIVE[run.size]:
        raise ValueError("Expected a smaller donor at the last calibration budget and the target")
    if (a.size, a.location, a.recipe) != (b.size, b.location, b.recipe) or any(
        c.stage != run.stage or c.transfer_recipe() != run.transfer_recipe() for c in (a, b)
    ):
        raise ValueError("Different donor trajectory, recipe or attention")
    if a.name != b.name and (b.resumed_at != a.end or parents.get(b.name) != a.name):
        raise ValueError("Unverified donor continuation")


def _check_staged_donor(
    donor: tuple[Path, Path], run: Checkpoint, updates: list[int], target: int, parents: dict[str, str]
) -> None:
    # The exact pilot IDs encode width, 16x mixture, handoff, training schedule and hardware.
    common = dict(stage="ctx65k", qk=1.48, log_scaling_power=1.0)
    training = attention_settings(dict(common, log_scaling_n_floor=16384, log_scaling_alpha=0.2))
    earlier = attention_settings(dict(common, log_scaling_n_floor=5632, log_scaling_alpha=0.113))
    if updates != [128, 256, 512] or target != 1024 or run.name != DIRECT or run.attention != training:
        raise ValueError("Expected d2048 direct 128/256/512 to 1024 with training attention")
    child, parent = D2048_65K_NAME.split("/")[-1], PILOTS["d2048", "16g"]
    if parents.get(child, parent) != parent:
        raise ValueError("Conflicting staged parent")
    staged = _chain(list(donor), [512, 1024], {child: parent})
    if staged.name != child or staged.attention != earlier:
        raise ValueError("Expected the staged d2048 donor with earlier inference")


def _predict(updates: list[int], target: int, y: np.ndarray) -> dict[str, np.ndarray]:
    if len(updates) == 1:
        return {"last": y[:, 0]}
    if len(updates) >= 3:
        return extrapolate(updates, target, y)
    # With two points each fitted line passes exactly through both observations.
    steps = np.array([*updates, target], dtype=float)
    first, last = y.T
    predictions = {"last": last}
    for name, axis in (("log", np.log(steps)), ("power-0.5", steps**-0.5)):
        past, future = np.diff(axis)
        predictions[name] = last + (last - first) * (future / past)
    return predictions


def fit(
    series: list[Path],
    updates: list[int],
    target: int,
    *,
    donor: tuple[Path, Path] | None = None,
    staged_donor: tuple[Path, Path] | None = None,
    verify: Path | None = None,
    parents: dict[str, str] | None = None,
    condition: str = "4k",
    start: int = 0,
) -> list[Curve]:
    """Fit per-repository draws, reserving the optional target checkpoint for verification."""
    n = len(updates)
    if len(series) != n or not n or updates[0] <= 0 or min(np.diff([*updates, target])) <= 0:
        raise ValueError("Supply increasing positive budgets below target and one score per budget")
    if n == 1 and (updates != [128] or target != 256 or not donor):
        raise ValueError("A single anchor is reserved for 128 to 256 with a smaller donor")
    paths = [*series, verify] if verify else list(series)
    run = _chain(paths, [*updates, target] if verify else updates, parents or {})
    if run.stage != "ctx65k" or condition not in ("4k", "16k") or start < 0:
        raise ValueError("Expected a 65K run, a 4k or 16k comparison and a nonnegative history threshold")
    if donor and staged_donor:
        raise ValueError("Choose one transfer experiment")
    if staged_donor:
        _check_staged_donor(staged_donor, run, updates, target, parents or {})
    elif donor:
        _check_donor(donor, run, updates[-1], target, parents or {})
    transfer = staged_donor or donor
    if transfer:
        paths.extend(transfer)
    arms = [read(path, (condition, "65k")) for path in paths]
    cohort, draws = paired_repositories(arms, start)
    recent, full = draws[..., 0], draws[..., 1]
    results = []
    for metric, data in (("gain", recent - full), ("full", full), ("recent", recent)):
        fits = _predict(updates, target, data[:, :n])
        last = fits["last"]
        if transfer:
            fits["staged_increment" if staged_donor else "increment"] = last + (data[:, -1] - data[:, -2])
        if donor and n > 1:
            fits["blend"] = (fits["increment"] + fits["power-0.5"]) / 2
        actual = change = errors = differences = None
        if verify:
            outcome = data[:, n]
            actual = _estimate(outcome)
            change = _estimate(outcome - last)
            errors = {k: _estimate(v - outcome) for k, v in fits.items()}
            differences = {k: _estimate(abs(v - outcome) - abs(last - outcome)) for k, v in fits.items()}
        results.append(
            Curve(
                size=run.size,
                series=series[-1].name,
                donor=transfer[1].name if transfer else None,
                condition=condition,
                cohort=cohort,
                metric=metric,
                observed={t: _estimate(data[:, i]) for i, t in enumerate(updates)},
                target=target,
                forecast={k: _estimate(v) for k, v in fits.items()},
                forecast_change={k: _estimate(v - last) for k, v in fits.items()},
                actual=actual,
                actual_change=change,
                error=errors,
                absolute_error_minus_last=differences,
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", type=Path, nargs="+", required=True)
    parser.add_argument("--updates", type=int, nargs="+", required=True)
    parser.add_argument("--target", type=int, required=True)
    transfer = parser.add_mutually_exclusive_group()
    transfer.add_argument("--donor", type=Path, nargs=2, metavar=("LAST", "TARGET"))
    transfer.add_argument("--staged-donor", type=Path, nargs=2, metavar=("STAGED512", "STAGED1024"))
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--resume", action="append", nargs=2, default=[], metavar=("CHILD_ID", "PARENT_ID"))
    parser.add_argument("--condition", choices=("4k", "16k"), default="4k")
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    parents = dict(args.resume)
    if len(parents) != len(args.resume):
        parser.error("Duplicate continuation ID")
    for row in fit(
        args.series,
        args.updates,
        args.target,
        donor=args.donor,
        staged_donor=args.staged_donor,
        verify=args.verify,
        parents=parents,
        condition=args.condition,
        start=args.start,
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
