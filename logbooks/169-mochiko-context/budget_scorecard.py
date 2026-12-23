# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Retrospective 65K budget forecasts for the original Mochiko pilots.

    uv run python -m logbooks.169-mochiko-context.budget_scorecard \
      --root scratch/scores --corpus /tmp/m169-eval65-v1.jsonl.gz --json

Use 8/32/64 to predict 128 and 8/32/64/128 for every later target. Default
gain is 4K minus full BPB. Pool within book and code, then average the two
before taking errors. Contrast forecasts predict each treatment minus 4x
standard. Each represented width gets equal weight, split among its arms.
Coverage can change with horizon. Paired intervals resample documents at
fixed training runs, sharing each draw across widths, budgets and recipes.
Use --balanced-through 512 to hold trials and donor choices fixed through
512. In this mode exclude every series missing any earlier horizon.

The transfer subset requires the same level or matched contrast at a smaller
width. Add the nearest such width's change from the last calibration save to
the target. Blend averages that prediction with inverse root. Transfer makes
no correction for hardware, training rate or handoff differences across widths.
Pass --resume CHILD_ID PARENT_ID for each additional verified continuation.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, attention_settings, matched_draws
from .dose import extrapolate
from .forecast import ACTIVE
from .horizon import _chain, _checkpoint

EARLY = (8, 32, 64)
TARGETS = (128, 256, 512, 1024, 2048)
ARMS = ("4", "4g", "16", "16g")
type Arm = tuple[str, str]

# The IDs distinguish shuffles that have the same weight, schedule and filename convention.
# The d512 4f/4fg pair uses the custom 1153-update 16K parent and seed 65536.
# Its absolute handoff step matches the stock 16/16g runs, but the parent and shuffle differ.
PILOTS = {
    ("d512", "4"): "cg169-d512-65k-x4-184-p1153-a5c2447e",
    ("d512", "4g"): "cg169-d512-65k-x4-184-p1153-growing-ed0cdeae",
    ("d512", "16"): "cg169-d512-65k-x16-128-0f9db6a4",
    ("d512", "16g"): "cg169-d512-65k-x16-128-growing-98f75f67",
    ("d768", "4"): "cg169-d768-65k-x4-128-54fd1d59",
    ("d768", "4g"): "cg169-d768-65k-x4-128-growing-d1f511ff",
    ("d768", "16"): "cg169-d768-65k-x16-384-76c8b9cb",
    ("d768", "16g"): "cg169-d768-65k-x16-128-growing-98f75f67",
    ("d1024", "4"): "cg169-d1024-65k-x4-128-54fd1d59",
    ("d1024", "4g"): "cg169-d1024-65k-x4-1024-growing-5c6482fa",
    ("d1024", "16"): "cg169-d1024-65k-x16-1024-bda4cc68",
    ("d1024", "16g"): "cg169-d1024-65k-x16-128-growing-98f75f67",
    ("d1536", "4"): "cg169-d1536-65k-x4-128-n4cp1-4cd795a8",
    ("d1536", "16"): "cg169-d1536-65k-x16-128-n4cp1-bf01be3f",
    ("d2048", "4"): "cg169-d2048-65k-x4-512-p2048-gb200-3a5e25c1",
    ("d2048", "4g"): "cg169-d2048-65k-x4-512-p2048-growing-gb200-bfcdf408",
    ("d2048", "16"): "cg169-d2048-65k-x16-512-p2048-gb200-13e81c70",
    ("d2048", "16g"): "cg169-d2048-65k-x16-512-p2048-growing-gb200-629d81bb",
}
PARENTS = {
    "cg169-d768-65k-x4-384-from128-82189c0f": PILOTS["d768", "4"],
    "cg169-d768-65k-x4-384-growing-from128-5e1ee3ab": PILOTS["d768", "4g"],
    "cg169-d768-65k-x16-384-growing-from128-adf862dd": PILOTS["d768", "16g"],
    "cg169-d1024-65k-x4-1024-from128-024c8e0d": PILOTS["d1024", "4"],
    "cg169-d1024-65k-x16-1024-growing-from128-0c8289fc": PILOTS["d1024", "16g"],
}


@dataclass(frozen=True)
class Trial:
    size: str
    arm: str
    donor: str | None


@dataclass(frozen=True)
class Comparison:
    mae: Estimate
    minus_last: Estimate
    minus_inverse_root: Estimate


@dataclass(frozen=True)
class Result:
    metric: str
    updates: tuple[int, ...]
    target: int
    balanced_through: int | None
    quantity: str
    subset: str
    trials: list[Trial]
    methods: dict[str, Comparison]


def _paths(root: Path, parents: dict[str, str], through: int | None) -> dict[Arm, dict[int, Path]]:
    paths = {}
    steps = (*EARLY, *(t for t in TARGETS if through is None or t <= through))
    for size in sorted(ACTIVE, key=ACTIVE.__getitem__):
        for arm in ARMS:
            tag = {"4": "4f", "4g": "4fg"}.get(arm, arm) if size == "d512" else arm
            files = {t: root / f"cg169-p65-{size}-65x{tag}-u{t}-a.jsonl" for t in steps}
            files = {t: p for t, p in files.items() if p.is_file()}
            if not {*EARLY, 128} <= files.keys() or (through is not None and len(files) != len(steps)):
                continue
            if _checkpoint(files[8]).name != PILOTS.get((size, arm)):
                raise ValueError(f"Unexpected primary trajectory for {size} {arm}")
            run = _chain(list(files.values()), list(files), parents)
            settings = dict(stage="ctx65k")
            if arm.endswith("g"):
                settings.update(qk=1.48, log_scaling_n_floor=16384, log_scaling_alpha=0.2, log_scaling_power=1.0)
            if run.attention != attention_settings(settings):
                raise ValueError(f"Unexpected inference settings for {size} {arm}")
            paths[size, arm] = files
    if not paths:
        raise ValueError("No complete 65K trajectories")
    return paths


def _compare(
    curves: dict[Arm, np.ndarray],
    updates: tuple[int, ...],
    target: int,
    quantity: str,
    metric: str,
    through: int | None,
) -> list[Result]:
    previous: dict[str, tuple[str, np.ndarray]] = {}
    errors = {}
    for (size, arm), data in curves.items():
        fit = extrapolate(list(updates), target, data[:, :-1])
        estimates = {"last": fit["last"], "inverse_root": fit["power-0.5"], "log": fit["log"]}
        if quantity == "contrast":
            estimates["zero"] = np.zeros_like(fit["last"])
        donor = None
        if arm in previous:
            donor, change = previous[arm]
            estimates["increment"] = fit["last"] + change
            estimates["blend"] = (estimates["increment"] + estimates["inverse_root"]) / 2
        previous[arm] = size, data[:, -1] - fit["last"]
        errors[Trial(size, arm, donor)] = {k: abs(v - data[:, -1]) for k, v in estimates.items()}

    results = []
    for subset in ("all", "transfer"):
        trials = [t for t in errors if subset == "all" or t.donor]
        if not trials:
            continue
        counts = Counter(t.size for t in trials)
        weights = [1 / counts[t.size] for t in trials]
        mae = {
            name: np.average([errors[t][name] for t in trials], axis=0, weights=weights) for name in errors[trials[0]]
        }
        methods = {
            name: Comparison(_estimate(x), _estimate(x - mae["last"]), _estimate(x - mae["inverse_root"]))
            for name, x in mae.items()
        }
        results.append(Result(metric, updates, target, through, quantity, subset, trials, methods))
    return results


def scorecard(
    root: Path,
    corpus: Path,
    metric: str = "gain",
    *,
    resume: dict[str, str] | None = None,
    balanced_through: int | None = None,
) -> list[Result]:
    """Compare predictions for each horizon with a complete prefix and verification point."""
    if balanced_through is not None and balanced_through not in TARGETS:
        raise ValueError("Use a scorecard horizon for balanced_through")
    if resume and any(k in PARENTS and PARENTS[k] != p for k, p in resume.items()):
        raise ValueError("Conflicting continuation parents")
    paths = _paths(root, PARENTS | (resume or {}), balanced_through)
    files = {(arm, t): path for arm, group in paths.items() for t, path in group.items()}
    samples = matched_draws(list(files.values()), corpus, ("book", "code"))
    pooled = (samples["book"] + samples["code"]) / 2
    short, full = pooled[..., 0], pooled[..., 1]
    values = dict(zip(files, {"gain": short - full, "short": short, "full": full}[metric].T, strict=True))
    results = []
    for target in TARGETS:
        updates = EARLY if target == 128 else (*EARLY, 128)
        levels = {
            key: np.column_stack([values[key, t] for t in (*updates, target)])
            for key, group in paths.items()
            if target in group
        }
        contrasts = {
            (size, arm): curve - levels[size, "4"]
            for (size, arm), curve in levels.items()
            if arm != "4" and (size, "4") in levels and (size != "d512" or arm == "4g")
        }
        results.extend(_compare(levels, updates, target, "level", metric, balanced_through))
        results.extend(_compare(contrasts, updates, target, "contrast", metric, balanced_through))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--metric", choices=("gain", "short", "full"), default="gain")
    parser.add_argument("--balanced-through", type=int, choices=TARGETS)
    parser.add_argument("--resume", nargs=2, action="append", default=[], metavar=("CHILD", "PARENT"))
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if len(dict(args.resume)) != len(args.resume):
        parser.error("Duplicate continuation ID")
    rows = scorecard(
        args.root, args.corpus, args.metric, resume=dict(args.resume), balanced_through=args.balanced_through
    )
    if args.json:
        for row in rows:
            print(json.dumps(asdict(row), allow_nan=False))
        return
    print(f"| Target | {args.metric} | Set | Widths | Trials | Method | MAE | MAE minus last [95%] |")
    print("|---:|---|---|---:|---:|---|---:|---:|")
    for row in rows:
        widths = len({t.size for t in row.trials})
        for name, score in row.methods.items():
            d = score.minus_last
            print(
                f"| {row.target} | {row.quantity} | {row.subset} | {widths} | {len(row.trials)} | {name} "
                f"| {score.mae.value:.6f} | {d.value:+.6f} [{d.low:+.6f}, {d.high:+.6f}] |"
            )


if __name__ == "__main__":
    main()
