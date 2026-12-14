# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Make the refill figure from the published loss counts and step timers."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure

STYLE = {
    "group": ("Group", "#215687", "o"),
    "prefetch": ("Prefetch", "#B94D0B", "^"),
    "completion": ("Completion", "#007565", "s"),
}
INK = "#152F46"


def plot(inputs):
    n = max(len(s) for s in inputs.values())
    assert 2 <= n <= 16
    fig = Figure(figsize=(11.8, 6.7), facecolor="white")
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=(1.35, 1)))
    fig.subplots_adjust(top=0.81, bottom=0.14, left=0.087, right=0.968, hspace=0.4)
    fig.text(0.054, 0.928, "Big Mochi refill on three racks", size=19, color=INK, weight="bold")
    fig.text(0.054, 0.879, "32 groups of 8 per update   /   Fixed family quotas   /   Age limit 8", size=11, color=INK)
    width = 0.77 / len(inputs)
    for index, (key, steps) in enumerate(inputs.items()):
        label, color, marker = STYLE[key]
        update = np.array([s["step"] for s in steps])
        assert (update == np.arange(1, len(steps) + 1)).all()
        total = np.cumsum([s["seconds"] for s in steps[1:]])
        tokens = np.cumsum([s["tokens"] for s in steps[1:]])
        top.plot(update[1:], tokens / total / 1000, label=label, lw=2.6, marker=marker, ms=5, color=color, zorder=3)
        offset = (index - (len(inputs) - 1) / 2) * width
        bottom.bar(update + offset, [s["wait"] / 60 for s in steps], color=color, width=width * 0.94, zorder=2)
    for ax in (top, bottom):
        ax.set_xlim(0.48, n + 0.52)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#E1E7EE", lw=0.9)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#8798A6")
        ax.tick_params(axis="both", length=0, pad=7, labelsize=10, colors=INK)
    top.set_title("Cumulative loss tokens/s since update 2, in thousands", loc="left", pad=9, weight="bold", color=INK)
    bottom.set_title("Minutes spent waiting for rollouts in each update", loc="left", pad=9, weight="bold", color=INK)
    bottom.set_xticks(np.arange(1, n + 1))
    bottom.set_xlabel("Optimizer update", labelpad=9, size=11, color=INK)
    fig.legend(loc="upper right", bbox_to_anchor=(0.977, 0.977), frameon=False, ncol=len(inputs), fontsize=11)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("records", nargs="+", type=Path)
    args = parser.parse_args()
    records = [json.loads(path.read_bytes()) for path in args.records]
    assert len(records) == 3 and all(not x["partial"] and len(x["steps"]) == 16 for x in records)
    inputs = {x["settings"]["refill"]: x["steps"] for x in records}
    assert inputs.keys() == STYLE.keys()
    with mpl.rc_context({"font.family": "DejaVu Sans"}):
        plot({k: inputs[k] for k in STYLE}).savefig(args.output, dpi=160)
