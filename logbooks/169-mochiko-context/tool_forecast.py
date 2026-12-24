# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast D2048 tool-argument BPB at two history caps on the same paired calls.

    uv run python -m logbooks.169-mochiko-context.tool_forecast \
        --branch direct --origin 512 --target 1024

Direct forecasts fit both losses against log updates on the latest three means.
Code transfers condition on the known change for the project portion of the
159-document panel. Scale both changes by the origin ratio of 65K tool BPB to
64K code BPB for code_scaled. The staged forecast uses the observed direct
tool change from 128 to 1833. Only --verify opens the recipient tool endpoint.

Intervals pair repositories across all tool arms and pool argument bytes.
They condition on the natural-code measurements and the training runs.
The short guard and joint win compare against the branch's own 65K parent.
Errors subtract observations. The maximum includes both losses and their
difference. Negative minus_hold favors the forecast over holding the origin.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .agent_extension import Metrics, _metrics, paired_totals, read
from .agent_long import BRANCHES, MIN_HISTORY
from .agent_report import paired_repositories
from .analysis import RESAMPLES, Estimate, _estimate
from .budget_decision import TOLERANCE
from .chunk_effect import panel_paths
from .direct_transfer import Panel
from .dose import extrapolate
from .joint_quality import Joint, _joint
from .mean_ladder import _read as _read_means

HORIZONS = {"direct": ((512, 1024), (512, 1833), (1024, 1833)), "staged": ((128, 1833),)}


@dataclass(frozen=True)
class Outcome:
    levels: Metrics
    minus_origin: Metrics
    minus_parent: Metrics
    short_guard: Joint
    joint: Joint


@dataclass(frozen=True)
class Error:
    signed: Metrics
    absolute_gain: Estimate
    max_error: Estimate
    minus_hold: Estimate


@dataclass(frozen=True)
class Code:
    dataset_hash: str
    checkpoints: dict[int, str]
    levels: dict[int, dict[str, float]]


@dataclass(frozen=True)
class Result:
    branch: str
    origin: int
    target: int
    cohort: dict[str, int]
    resamples: int
    checkpoints: dict[str, str]
    observed: dict[str, Metrics]
    code: Code | None
    forecast: dict[str, Outcome]
    actual: Outcome | None
    errors: dict[str, Error]


def _tools(root: Path, branch: str, prefix: tuple[int, ...], target: int, verify: bool):
    manifests, runs = {}, {}
    plan = {branch: (0, *prefix, target) if verify else (0, *prefix)}
    if branch == "staged":
        plan["direct"] = BRANCHES["staged"]
    for recipe, steps in plan.items():
        label = "dir" if recipe == "direct" else "ih"
        for t in steps:
            name = f"u{t}" if t else "parent"
            stem = f"262x16{label}mean-u{t}" if t else f"65{label}"
            path = root / f"cg169-agent262-d2048-{stem}-a.jsonl"
            run = read(path, manifests)
            if (run.branch, run.name) != (recipe, name):
                raise ValueError(f"Wrong tool branch or checkpoint in {path}")
            runs[f"{recipe}_{name}"] = run
    # Check exact sessions, lengths, calls and cohort before sharing each draw.
    paired_totals(runs)
    cohort, draws = paired_repositories([r.calls for r in runs.values()], MIN_HISTORY)
    return cohort, {k: r.checkpoint for k, r in runs.items()}, dict(zip(runs, draws.swapaxes(0, 1), strict=True))


def _outcome(x: np.ndarray, origin: np.ndarray, parent: np.ndarray) -> Outcome:
    delta = x - parent
    cap, full = delta.T
    gain = cap - full
    slack = TOLERANCE - cap
    guard = _joint(slack >= 0, slack)
    joint = _joint((slack >= 0) & (full < 0) & (gain > 0), np.minimum.reduce([slack, -full, gain]))
    return Outcome(_metrics(x), _metrics(x - origin), _metrics(delta), guard, joint)


def _worst(error: np.ndarray) -> np.ndarray:
    cap, full = error.T
    return np.maximum.reduce([abs(cap), abs(full), abs(cap - full)])


def fit(
    root: Path,
    branch: str,
    origin: int,
    target: int,
    *,
    project: Panel | None = None,
    verify: bool = False,
) -> Result:
    """Forecast one registered horizon, keeping the recipient tool endpoint sealed by default."""
    if (origin, target) not in HORIZONS.get(branch, ()):
        raise ValueError("Choose a registered tool forecast horizon")
    prefix = (origin // 4, origin // 2, origin) if branch == "direct" else (origin,)
    cohort, checkpoints, data = _tools(root, branch, prefix, target, verify)
    parent = data[f"{branch}_parent"]
    hold = data[f"{branch}_u{origin}"]
    predictions = {"hold": hold}
    code = None
    if branch == "direct":
        if project is None:
            raise ValueError("The direct code transfer requires the cross-panel projects")
        history = np.stack([data[f"direct_u{t}"] for t in prefix], axis=-1)
        line = extrapolate(list(prefix), target, history.reshape(-1, len(prefix)))["log"]
        predictions["log"] = line.reshape(hold.shape)
        steps = (origin, target)
        ids, _, curves = _read_means(root, {"project262": project}, {"d2048": steps}, None)
        for t in steps:
            key = f"direct_u{t}"
            if key in checkpoints and checkpoints[key] != ids["d2048"][t]:
                raise ValueError(f"Code and tool means differ at {t}")
        # Row zero is the fixed observed code estimate. Project documents and
        # tool repositories have no shared bootstrap sampling units.
        levels = {t: curves["code"]["d2048"][t][0, 2:4] for t in steps}
        code = Code(
            project.sha256, ids["d2048"], {t: {"64k": float(x[0]), "full": float(x[1])} for t, x in levels.items()}
        )
        change = levels[target] - levels[origin]
        if levels[origin][0] <= 0:
            raise ValueError("Scaling requires positive origin code BPB")
        predictions["code"] = hold + change
        predictions["code_scaled"] = hold + (hold[:, :1] / levels[origin][0]) * change
    else:
        end = data[f"direct_u{target}"]
        predictions["transfer"] = hold + (end - data[f"direct_u{origin}"])
        predictions["copy"] = end

    actual, errors = None, {}
    if verify:
        truth = data.pop(f"{branch}_u{target}")
        actual = _outcome(truth, hold, parent)
        baseline = _worst(hold - truth)
        for method, prediction in predictions.items():
            error = prediction - truth
            worst = _worst(error)
            absolute_gain = abs(error[:, 0] - error[:, 1])
            errors[method] = Error(
                _metrics(error), _estimate(absolute_gain), _estimate(worst), _estimate(worst - baseline)
            )
    return Result(
        branch,
        origin,
        target,
        cohort,
        RESAMPLES,
        checkpoints,
        {k: _metrics(v) for k, v in data.items()},
        code,
        {k: _outcome(v, hold, parent) for k, v in predictions.items()},
        actual,
        errors,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--branch", choices=HORIZONS, required=True)
    parser.add_argument("--origin", type=int, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    project = panel_paths(args.corpus_dir, "cross")["project262"] if args.branch == "direct" else None
    result = fit(args.root, args.branch, args.origin, args.target, project=project, verify=args.verify)
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
