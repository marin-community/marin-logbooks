# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Render the complete scaling summary as a scientific figure."""

import argparse
import json
from pathlib import Path

import numpy as np
from analyze import SIZES
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

LABELS = {"swe100": "SWE-100", "tb2": "Terminal-Bench 2.0", "bfcl": "BFCL", "aime": "AIME"}


def scaling_figure(report: dict) -> Figure:
    """Plot sealed means, task confidence intervals and positive-size fits."""
    benchmarks = report["benchmarks"]
    figure = Figure(figsize=(11, 9))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2).ravel()
    sizes = np.asarray(SIZES[1:])
    grid = np.geomspace(sizes[0], sizes[-1], 200)
    for axis, (name, label) in zip(axes, LABELS.items(), strict=True):
        result = benchmarks[name]
        points = result["points"]
        means = 100 * np.asarray([points[str(n)]["conditional_mean"] for n in sizes])
        intervals = 100 * np.asarray([points[str(n)].get("task_bootstrap_ci95", [np.nan, np.nan]) for n in sizes])
        if np.isfinite(intervals).any():
            axis.vlines(sizes, intervals[:, 0], intervals[:, 1], color="#1668a6")
        axis.plot(sizes, means, "o", color="#1668a6", label="SFT scored-trial mean")
        base = points["0"]
        axis.axhline(100 * base["conditional_mean"], color="#c77b19", linestyle=":", label="0-trace base")
        if baseline_interval := base.get("task_bootstrap_ci95"):
            axis.axhspan(*[100 * x for x in baseline_interval], color="#c77b19", alpha=0.12)
        if fit := result.get("fit"):
            axis.plot(
                grid, fit["intercept_pp"] + fit["slope_pp_per_decade"] * np.log10(grid), color="#333333", label="OLS fit"
            )
            lower, upper = fit["slope_task_bootstrap_ci95"]
            r_squared = "undefined" if fit["r_squared"] is None else f"{fit['r_squared']:.2f}"
            title = (
                f"{label}\nSlope {fit['slope_pp_per_decade']:+.2f} [{lower:.2f}, {upper:.2f}] pp/decade\n"
                f"R² {r_squared}, RMSE {fit['rmse_pp']:.2f}, LOO RMSE {fit['leave_one_size_out_rmse_pp']:.2f} pp"
            )
        else:
            coverage = [points[str(n)]["coverage"] for n in sizes]
            title = f"{label}\nSFT coverage {min(coverage):.1%} to {max(coverage):.1%}\nBelow the regression threshold"
        axis.set_title(title, fontsize=10)
        axis.set_xscale("log")
        axis.set_xticks(sizes, [f"{n:,}" for n in sizes], fontsize=8)
        axis.set_ylim(0, 100)
        axis.set_xlabel("Nested training traces (log scale)")
        axis.set_ylabel("Task success (%)")
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.045), ncols=3, frameon=False)
    figure.suptitle("Snowball fixed-recipe agentic SFT scaling", fontsize=15)
    figure.text(
        0.5,
        0.012,
        "Means and paired task CIs use scored trials. CIs omit training-seed variation.\n"
        "The base is excluded from regression. LOO holds out one training size at a time.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.10, 1, 0.95))
    return figure


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    scaling_figure(json.loads(args.summary.read_text())).savefig(args.output, dpi=200)
