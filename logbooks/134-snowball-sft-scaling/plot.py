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
    """Plot the observed change from the base and the joint fit."""
    benchmarks = report["benchmarks"]
    figure = Figure(figsize=(11, 9))
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2).ravel()
    sizes = np.asarray(SIZES)
    grid = np.geomspace(sizes[1], sizes[-1], 200)
    for axis, (name, label) in zip(axes, LABELS.items(), strict=True):
        result = benchmarks[name]
        points = result["points"]
        means = 100 * np.asarray([points[str(n)]["conditional_mean"] for n in sizes])
        intervals = 100 * np.asarray([points[str(n)].get("task_bootstrap_ci95", [np.nan, np.nan]) for n in sizes])
        axis.vlines(sizes[:1], intervals[:1, 0], intervals[:1, 1], color="#c77b19")
        axis.vlines(sizes[1:], intervals[1:, 0], intervals[1:, 1], color="#1668a6")
        axis.plot(sizes, means, color="#1668a6", alpha=0.35, linewidth=1)
        axis.plot(sizes[1:], means[1:], "o", color="#1668a6", label="Trained checkpoint")
        axis.plot(0, means[0], "o", color="#c77b19", label="Zero-trace base")
        title = f"{label}\n1k vs. base {means[1] - means[0]:+.2f} pp"
        if fit := result.get("fit_with_base"):
            first_dose = fit["base_pp"] + fit["first_dose_step_pp"]
            axis.plot(
                grid,
                first_dose + fit["slope_pp_per_decade"] * np.log10(grid / sizes[1]),
                "--",
                color="#333333",
                label="Fitted trend",
            )
            title += f" · Post-SFT slope {fit['slope_pp_per_decade']:+.2f} pp/decade"
        else:
            coverage = [points[str(n)]["coverage"] for n in sizes[1:]]
            title += f" · SFT coverage {min(coverage):.1%} to {max(coverage):.1%}"
        axis.set_title(title, fontsize=10)
        axis.set_xscale("symlog", linthresh=sizes[1])
        axis.set_xticks(sizes, [f"{n:,}" for n in sizes], fontsize=8)
        axis.set_ylim(0, 100)
        axis.set_xlabel("Nested training traces")
        axis.set_ylabel("Task success (%)")
        axis.grid(alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.045), ncols=3, frameon=False)
    figure.suptitle("Snowball fixed-recipe agentic SFT scaling", fontsize=15)
    figure.text(
        0.5,
        0.012,
        "Points show scored-trial means. Error bars show 95% task-bootstrap intervals at ≥90% coverage.\n"
        "The joint fit estimates the first-dose step from zero and a log-dose trend across trained checkpoints.",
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
