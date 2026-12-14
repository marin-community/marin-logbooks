# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Fit per-benchmark scaling with paired task bootstrap and held-out sizes."""

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIZES = (0, 1000, 3162, 10000, 31623, 94334)
TRIALS = 3
BOOTSTRAPS = 10000
OT_SLOPES = {"swe100": {"qwen3_32b": 14.8, "qwen3_8b": 13.0}, "tb2": {"qwen3_32b": 5.7, "qwen3_8b": 3.2}}


@dataclass(frozen=True)
class Trial:
    traces: int
    benchmark: str
    task_id: str
    trial: int
    score: float | None


def fit(scores: np.ndarray, traces: tuple[int, ...]) -> dict:
    """Fit pp against log10 positive trace counts, holding out each size in turn."""
    x = np.log10(np.asarray(traces, dtype=float))
    y = 100 * scores
    design = np.column_stack((np.ones(len(x)), x))
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = y - design @ np.asarray([intercept, slope])
    total = np.sum((y - y.mean()) ** 2)
    held_out = []
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        coef = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
        held_out.append(float(y[i] - design[i] @ coef))
    return {
        "intercept_pp": float(intercept),
        "slope_pp_per_decade": float(slope),
        "r_squared": float(1 - np.sum(residuals**2) / total) if total > 0 else None,
        "rmse_pp": float(np.sqrt(np.mean(residuals**2))),
        "leave_one_size_out_rmse_pp": float(np.sqrt(np.mean(np.square(held_out)))),
        "leave_one_size_out_errors_pp": dict(zip(map(str, traces), held_out, strict=True)),
    }


def change_from_base(point: dict, base: dict, draws: np.ndarray | None, base_draws: np.ndarray | None) -> dict:
    if point["conditional_mean"] is None or base["conditional_mean"] is None:
        return {}
    low, high = point["assigned_mean_bounds"]
    base_low, base_high = base["assigned_mean_bounds"]
    result = {
        "change_pp": 100 * (point["conditional_mean"] - base["conditional_mean"]),
        "assigned_change_bounds_pp": [100 * (low - base_high), 100 * (high - base_low)],
    }
    if draws is not None and base_draws is not None:
        result["task_bootstrap_ci95_pp"] = np.nanquantile(100 * (draws - base_draws), [0.025, 0.975]).tolist()
    return result


def fit_with_base(points: dict, bootstrap_means: np.ndarray) -> dict:
    """Fit a step at the first measured training dose and a positive-dose log trend."""
    trained = np.asarray(SIZES) > 0
    log_dose = np.zeros(len(SIZES))
    log_dose[trained] = np.log10(np.asarray(SIZES)[trained] / SIZES[1])
    design = np.column_stack((np.ones(len(SIZES)), trained, log_dose))
    means = np.asarray([points[str(n)]["conditional_mean"] for n in SIZES])
    scores = 100 * means
    weights = np.linalg.pinv(design)
    base, step, slope = weights @ scores
    residuals = scores - design @ [base, step, slope]
    total = np.sum((scores - scores.mean()) ** 2)
    interval = np.nanquantile(100 * bootstrap_means @ weights[1], [0.025, 0.975]).tolist()
    return {
        "base_pp": float(base),
        "first_dose_traces": SIZES[1],
        "first_dose_step_pp": float(step),
        "first_dose_step_task_bootstrap_ci95_pp": interval,
        "slope_pp_per_decade": float(slope),
        "r_squared": float(1 - np.sum(residuals**2) / total) if total > 0 else None,
        "rmse_pp": float(np.sqrt(np.mean(residuals**2))),
    }


def analyze(rows: list[Trial], cohorts: dict[str, list[str]], *, min_coverage: float = 1.0) -> dict:
    if not 0 < min_coverage <= 1:
        raise ValueError("Minimum coverage must be in (0, 1]")
    by_benchmark = defaultdict(dict)
    for row in rows:
        if row.benchmark not in cohorts or row.task_id not in cohorts[row.benchmark]:
            raise ValueError("Trial outside the frozen cohort")
        if row.traces not in SIZES or row.trial not in range(TRIALS):
            raise ValueError("Trial outside the frozen size/repetition grid")
        if row.score is not None and (not np.isfinite(row.score) or not 0 <= row.score <= 1):
            raise ValueError("Score must be a fraction or null for infrastructure absence")
        key = (row.traces, row.task_id, row.trial)
        if key in by_benchmark[row.benchmark]:
            raise ValueError("Duplicate trial identity: select the terminal retry before analysis")
        by_benchmark[row.benchmark][key] = row.score
    results = {}
    for benchmark, tasks in cohorts.items():
        if not tasks or len(set(tasks)) != len(tasks):
            raise ValueError("Cohort task identities must be nonempty and unique")
        scores = np.full((len(SIZES), len(tasks), TRIALS), np.nan)
        available = by_benchmark[benchmark]
        for i, traces in enumerate(SIZES):
            for j, task in enumerate(tasks):
                for trial in range(TRIALS):
                    value = available.get((traces, task, trial))
                    if value is not None:
                        scores[i, j, trial] = value
        complete = bool(np.isfinite(scores).all())
        rng = np.random.default_rng(134)
        draws = rng.integers(0, len(tasks), size=(BOOTSTRAPS, len(tasks)))
        points = {}
        boot_means = {}
        for i, traces in enumerate(SIZES):
            observed = scores[i]
            count = int(np.isfinite(observed).sum())
            expected = observed.size
            bounds = [float(np.nansum(observed) / expected), float((np.nansum(observed) + expected - count) / expected)]
            point = {
                "scored": count,
                "assigned": expected,
                "coverage": count / expected,
                "conditional_mean": float(np.nanmean(observed)) if count else None,
                "assigned_mean_bounds": bounds,
            }
            if count / expected >= min_coverage:
                sampled_count = np.isfinite(observed).sum(axis=1)[draws].sum(axis=1)
                sampled_sum = np.nansum(observed, axis=1)[draws].sum(axis=1)
                means = np.divide(sampled_sum, sampled_count, out=np.full(BOOTSTRAPS, np.nan), where=sampled_count > 0)
                point["task_bootstrap_ci95"] = np.nanquantile(means, [0.025, 0.975]).tolist()
                boot_means[traces] = means
            points[str(traces)] = point
        for traces in SIZES[1:]:
            points[str(traces)]["change_from_base"] = change_from_base(
                points[str(traces)], points["0"], boot_means.get(traces), boot_means.get(0)
            )
        eligible = len(boot_means) == len(SIZES)
        result: dict = {
            "points": points,
            "complete": complete,
            "eligible": eligible,
            "ot_agent_reference_slopes": OT_SLOPES.get(benchmark),
        }
        if eligible:
            paired_draws = np.stack([boot_means[n] for n in SIZES], axis=1)
            result["fit_with_base"] = fit_with_base(points, paired_draws)
            means = np.asarray([points[str(n)]["conditional_mean"] for n in SIZES[1:]])
            result["fit"] = fit(means, SIZES[1:])
            x = np.log10(np.asarray(SIZES[1:], dtype=float))
            centered = x - x.mean()
            weights = 100 * centered / np.sum(centered**2)
            slopes = paired_draws[:, 1:] @ weights
            ci = np.nanquantile(slopes, [0.025, 0.975]).tolist()
            result["fit"]["slope_task_bootstrap_ci95"] = ci
            bounds = np.asarray([points[str(n)]["assigned_mean_bounds"] for n in SIZES[1:]])
            weighted_bounds = weights[:, None] * bounds
            result["fit"]["assigned_slope_bounds_pp_per_decade"] = [
                float(weighted_bounds.min(axis=1).sum()),
                float(weighted_bounds.max(axis=1).sum()),
            ]
            strong = ci[0] > 0 and result["fit"]["r_squared"] is not None and result["fit"]["r_squared"] >= 0.9
            strong = strong and result["fit"]["leave_one_size_out_rmse_pp"] <= 5
            result["decision"] = "strong within-size replication" if strong else "strong replication criteria not met"
        else:
            result["decision"] = "inconclusive: coverage below the required threshold"
        results[benchmark] = result
    return {
        "benchmarks": results,
        "min_coverage": min_coverage,
        "bootstrap": {
            "unit": "task, paired across sizes; all three repetitions stay together",
            "draws": BOOTSTRAPS,
            "seed": 134,
        },
        "scope": "one Snowball model size, one training seed, one pinned Terminus-2 harness",
        "limitations": (
            "CIs omit training-seed and training-subset variation. "
            "Estimates use scored trials. Selective missingness can move the fit within the assigned-trial bounds. "
            "OT-Agent references average checkpoints; this series evaluates fixed endpoints."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trials", type=Path)
    parser.add_argument("--cohorts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-coverage", type=float, default=1.0)
    args = parser.parse_args()
    trials = [Trial(**json.loads(line)) for line in args.trials.read_text().splitlines() if line.strip()]
    report = analyze(trials, json.loads(args.cohorts.read_text()), min_coverage=args.min_coverage)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
