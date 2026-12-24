# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Forecast the effect of interleaving full and cut batches over 64 updates at 262K.

    uv run python -m logbooks.169-mochiko-context.periodic_effect \
        --panel cross --recipient d1536 --period 2

Only --verify opens this recipient's periodic scores. The primary comparison
uses the uniform 8/16/32/64 weight mean. Raw endpoints are secondary.
All predictions and errors are in BPB. Predict periodic minus full history
as (r - 1) times full history minus 65K cuts. The primary r is the full
fraction, 1/k for --period k or 3/4 for --cut-period 4. The latter also
predicts the midpoint of full and the observed half-frequency recipe
at this width. Cut, full and sqrt use 0, 1 and sqrt(full fraction).
Transfer fits a single r to smaller widths' equally pooled G64 effects
with ridge toward the full fraction. Refit
on each paired document resample, conditional on the same training runs.

The speed comparison requires at most .0005 added loss at 4K, 16K, 64K
and full, and at most .0005 lower G64, in both sources. Against cut and
matched 65K training require lower full, higher G64 and the same short caps.
Matched saves use the full-history arm's analytic FLOP budget. On verification,
--gpu-hours FULL PERIODIC accepts measured costs for the same 64 updates on
the same hardware and clock. Report a qualified speedup only on a point pass
in both sources against full. Errors are forecast minus observation.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np

from .analysis import Estimate, _check_corpus, _check_match, _estimate
from .budget_decision import TOLERANCE
from .chunk_boundary import CUT_PERIODIC_PILOTS, CUT_PILOTS, PERIODIC_PILOTS
from .chunk_effect import panel_paths
from .conditional_ensemble import _samples
from .contrast_effect import Joint
from .density_effect import PANELS_USED, PROJECT_OVERLAP, _joint, _scores
from .direct_262 import PILOTS
from .direct_transfer import Panel
from .horizon_262 import METRICS, _summary
from .long_books import HISTORY_GRID
from .matched_continuation import DIRECT_65K, MATCHED_PILOTS, offsets
from .mean_transfer import _mean_id
from .paired_control import Trajectory
from .pool_audit import overlapping_uid
from .pool_effect import Metrics, Scores
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import PILOT_WINDOW

METHODS = ("mean", "raw")
TARGET = PILOT_WINDOW[-1]
RIDGE = 0.0005**2
PERIODS = (2, 4)
DOMAINS = ("book", "code")
SOURCES = (*DOMAINS, "book_code")
type Levels = dict[str, np.ndarray]
type Checks = dict[str, dict[str, Joint]]


class PeriodicBatch(StrEnum):
    FULL = "full"
    CUT = "cut"


@dataclass(frozen=True)
class Forecast:
    levels: dict[str, Metrics]
    prediction: dict[str, Metrics]
    actual: Metrics | None
    error: dict[str, Metrics]
    max_absolute_error: dict[str, Estimate]
    advantage_over_primary: dict[str, Estimate]
    periodic_minus_cut: dict[str, Metrics]
    periodic_minus_matched: dict[str, Metrics]
    joint: Checks


@dataclass(frozen=True)
class Timing:
    full_gpu_hours: float
    periodic_gpu_hours: float
    speedup: float
    qualified_speedup: dict[str, float | None]


@dataclass(frozen=True)
class Result:
    recipient: str
    period: int
    periodic_batch: PeriodicBatch
    target: int
    mean_window: tuple[int, ...]
    matched_mean_window: tuple[int, ...]
    donors: tuple[str, ...]
    transfer_status: str
    recovery: dict[str, dict[str, Estimate]]
    checkpoints: dict[str, dict[str, str]]
    panels: dict[str, str]
    documents: dict[str, int]
    excluded: str | None
    outcomes: dict[str, dict[str, Forecast]]
    both_sources: dict[str, Checks]
    timing: Timing | None


def _read(
    root: Path,
    panels: dict[str, Panel],
    size: str,
    run: Trajectory,
    reference: dict[str, Scores],
    checkpoints: dict[str, str],
    exclude_overlap: str | None,
) -> Levels:
    """Pair one arm at a time so verification cannot change the forecast matrix."""
    paths = [_checkpoint(f"grug/{run.pilot}", step) for step in run.steps]
    files: dict[str, Scores] = {method: {} for method in METHODS}
    for tag, panel in panels.items():
        source = PANELS[tag][0]
        for method in METHODS:
            suffix = run.mean_suffix if method == "mean" else ""
            path = root / f"cg169-{tag}-{size}-{run.stem}{suffix}-u{TARGET}-a.jsonl"
            checkpoint = _mean_id(path, paths) if suffix else paths[-1]
            key = f"{method}_{run.arm}"
            if checkpoints.setdefault(key, checkpoint) != checkpoint:
                raise ValueError(f"Different checkpoint manifests across sources for {key}")
            data = _scores(path, panel, source, size, checkpoint)
            if tag not in reference:
                _check_corpus(panel.corpus, data, HISTORY_GRID, [source], 0)
                reference[tag] = data
            else:
                _check_match(reference[tag], data)
                if any(row.n_tokens != reference[tag][k].n_tokens for k, row in data.items()):
                    raise ValueError(f"Changed target token counts in {path}")
            if tag == "project262" and exclude_overlap is not None:
                skip = overlapping_uid(panel.sha256, (row.uid for row in data.values()), exclude_overlap)
                data = {k: row for k, row in data.items() if row.uid != skip}
                if not data:
                    raise ValueError("Exclusion would leave an empty project panel")
            files[method].update(data)

    samples = _samples(files["mean"], list(DOMAINS), list(METRICS[:3]), list(files.values()))
    # Axes per estimator are source (including book_code), paired draw, metric.
    levels = []
    for source in SOURCES:
        views = samples[source]
        views["G64"] = views["64k"] - views["full"]
        levels.append(np.stack([views[k] for k in METRICS], axis=-1))
    return {method: np.stack([x[:, i] for x in levels]) for i, method in enumerate(METHODS)}


def _recovery(donors: list[Levels], fraction: float, draws: int) -> Levels:
    """Fit one through-origin G64 slope per draw on equally weighted book and code."""
    rates = {"primary": fraction, "cut": 0.0, "full": 1.0, "sqrt": fraction**0.5}
    ratios = {name: np.full(draws, r) for name, r in rates.items()}
    if donors:
        pooled, g = SOURCES.index("book_code"), METRICS.index("G64")
        x = np.stack([d["full"][pooled, :, g] - d["cut"][pooled, :, g] for d in donors])
        y = np.stack([d["periodic"][pooled, :, g] - d["cut"][pooled, :, g] for d in donors])
        ratios["transfer"] = ((x * y).sum(axis=0) + RIDGE * fraction) / ((x * x).sum(axis=0) + RIDGE)
    return ratios


def _checks(deltas: dict[str, Levels]) -> dict[str, Checks]:
    """Require each comparison to pass in every supplied domain on the same draw."""
    joint: dict[str, Checks] = {key: {} for key in (*SOURCES, "both")}
    for name, comparisons in deltas.items():
        masks = {}
        for reference, delta in comparisons.items():
            short = (delta[..., :3] <= TOLERANCE).all(axis=-1)
            loss, gain = delta[..., 3], delta[..., 4]
            if reference == "full":
                ok = short & (loss <= TOLERANCE) & (gain >= -TOLERANCE)
            else:
                ok = short & (loss < 0) & (gain > 0)
            masks[reference] = ok
        masks["all"] = np.logical_and.reduce(list(masks.values()))
        for i, source in enumerate(SOURCES):
            joint[source][name] = {key: _joint(passed[i]) for key, passed in masks.items()}
        joint["both"][name] = {key: _joint(passed[:2].all(axis=0)) for key, passed in masks.items()}
    return joint


def _forecast(levels: Levels, rates: Levels) -> tuple[dict[str, Forecast], Checks]:
    effect = levels["full"] - levels["cut"]
    predictions = {k: (r[:, None] - 1.0) * effect for k, r in rates.items()}
    if "half" in levels:
        predictions["midpoint"] = (levels["half"] - levels["full"]) / 2
    values = predictions.copy()
    errors = {}
    if "periodic" in levels:
        values["actual"] = levels["periodic"] - levels["full"]
        errors = {k: prediction - values["actual"] for k, prediction in predictions.items()}
    worst = {k: abs(x).max(axis=-1) for k, x in errors.items()}
    deltas = {
        k: {"full": x, "cut": x + effect, "matched": x + (levels["full"] - levels["matched"])} for k, x in values.items()
    }
    checks = _checks(deltas)
    results = {}
    for i, source in enumerate(SOURCES):
        results[source] = Forecast(
            levels={k: _summary(x[i]) for k, x in levels.items()},
            prediction={k: _summary(x[i]) for k, x in predictions.items()},
            actual=_summary(values["actual"][i]) if "actual" in values else None,
            error={k: _summary(x[i]) for k, x in errors.items()},
            max_absolute_error={k: _estimate(x[i]) for k, x in worst.items()},
            advantage_over_primary={k: _estimate(worst["primary"][i] - x[i]) for k, x in worst.items()},
            periodic_minus_cut={k: _summary(x["cut"][i]) for k, x in deltas.items()},
            periodic_minus_matched={k: _summary(x["matched"][i]) for k, x in deltas.items()},
            joint=checks[source],
        )
    return results, checks["both"]


def compare(
    root: Path,
    panels: dict[str, Panel],
    recipient: str,
    period: int,
    *,
    periodic_batch: PeriodicBatch = PeriodicBatch.FULL,
    verify: bool = False,
    transfer: bool = True,
    exclude_overlap: str | None = None,
    gpu_hours: tuple[float, float] | None = None,
) -> Result:
    """Forecast from measured controls and smaller widths before opening the recipient arm."""
    if not any(panels.keys() == set(GROUPS[group]) for group in PANELS_USED):
        raise ValueError("Select a complete cross or fresh panel")
    if exclude_overlap is not None and "project262" not in panels:
        raise ValueError("Exclusion requires project262")
    if periodic_batch == PeriodicBatch.CUT:
        registry, stem, fraction = CUT_PERIODIC_PILOTS, "262x16cutperiod", 0.75
    else:
        registry, stem = PERIODIC_PILOTS, "262x16period"
        if period not in PERIODS:
            raise ValueError("Use a registered periodic pilot at period 2 or 4")
        fraction = 1 / period
    if (recipient, period) not in registry:
        raise ValueError("Use a registered periodic pilot for this schedule")
    if gpu_hours is not None and (not verify or not all(np.isfinite(h) and h > 0 for h in gpu_hours)):
        raise ValueError("Supply positive measured GPU hours for both arms only with --verify")
    donors = tuple(size for size in CUT_PILOTS if transfer and int(size[1:]) < int(recipient[1:]))
    reference, checkpoints = {}, {}
    levels: dict[str, dict[str, Levels]] = {}
    matched = offsets(recipient)[: len(PILOT_WINDOW)]
    for size in (*donors, recipient):
        origin = DIRECT_65K[size][1]
        steps = tuple(origin + t for t in PILOT_WINDOW)
        runs = [
            Trajectory("full", "262x16dir", PILOTS[size], steps),
            Trajectory("cut", "262x16chunk", CUT_PILOTS[size], steps),
        ]
        if size == recipient:
            runs.append(Trajectory("matched", "65matched", MATCHED_PILOTS[size], tuple(origin + t for t in matched)))
            if periodic_batch == PeriodicBatch.CUT:
                runs.append(Trajectory("half", "262x16period2", PERIODIC_PILOTS[size, 2], steps))
        if size != recipient or verify:
            runs.append(Trajectory("periodic", f"{stem}{period}", registry[size, period], steps))
        checkpoints[size] = {}
        levels[size] = {method: {} for method in METHODS}
        for run in runs:
            draws = _read(root, panels, size, run, reference, checkpoints[size], exclude_overlap)
            for method in METHODS:
                levels[size][method][run.arm] = draws[method]

    recovery, both = {}, {}
    outcomes: dict[str, dict[str, Forecast]] = {source: {} for source in SOURCES}
    for method in METHODS:
        local = levels[recipient][method]
        rates = _recovery([levels[d][method] for d in donors], fraction, local["full"].shape[1])
        recovery[method] = {k: _estimate(r) for k, r in rates.items()}
        forecast, both[method] = _forecast(local, rates)
        for source in SOURCES:
            outcomes[source][method] = forecast[source]

    documents = {PANELS[tag][0]: sum(r.condition == "full" for r in rows.values()) for tag, rows in reference.items()}
    documents["code"] -= int(exclude_overlap is not None)
    timing = None
    if gpu_hours is not None:
        speedup = gpu_hours[0] / gpu_hours[1]
        qualified = {m: speedup if speedup > 1 and both[m]["actual"]["full"].passed else None for m in METHODS}
        timing = Timing(*gpu_hours, speedup, qualified)
    return Result(
        recipient,
        period,
        periodic_batch,
        TARGET,
        PILOT_WINDOW,
        matched,
        donors,
        "fitted" if donors else ("no smaller width" if transfer else "disabled"),
        recovery,
        checkpoints,
        {tag: panel.sha256 for tag, panel in panels.items()},
        documents,
        exclude_overlap,
        outcomes,
        both,
        timing,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=PANELS_USED, required=True)
    parser.add_argument("--recipient", choices=CUT_PILOTS, required=True)
    schedule = parser.add_mutually_exclusive_group(required=True)
    schedule.add_argument("--period", type=int, choices=PERIODS)
    schedule.add_argument("--cut-period", type=int, choices=(4,))
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--gpu-hours", type=float, nargs=2, metavar=("FULL", "PERIODIC"))
    parser.add_argument("--no-transfer", action="store_true", help="Skip all smaller-width scores.")
    parser.add_argument("--exclude-overlap", nargs="?", const=PROJECT_OVERLAP, type=str.lower, metavar="HEX")
    args = parser.parse_args()
    result = compare(
        args.root,
        panel_paths(args.corpus_dir, args.panel),
        args.recipient,
        args.period or args.cut_period,
        periodic_batch=PeriodicBatch.CUT if args.cut_period else PeriodicBatch.FULL,
        verify=args.verify,
        transfer=not args.no_transfer,
        exclude_overlap=args.exclude_overlap,
        gpu_hours=args.gpu_hours,
    )
    print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
