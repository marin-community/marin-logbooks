# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare two expiry limits using aggregate trainer receipts."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

INK = "#183145"
COOL = "#2F5783"
WARM = "#B24A04"
LABELS = {
    "if_calendar": "IF Calendar",
    "ifeval": "IFEval",
    "polaris": "Polaris",
    "reasoning_gym": "Reasoning Gym",
    "stem_mcqa_rima": "STEM MCQA RIMA",
    "calibforge": "CalibForge",
    "all": "All families",
}


def plot(pair):
    low, high = pair
    settings = low["settings"]
    threshold, limit = (x["settings"]["limit"] for x in pair)
    assert (threshold, limit) in ((8, 16), (16, 32))
    assert {**settings, "limit": limit} == high["settings"]
    assert len(low["steps"]) == len(high["steps"])
    n = len(low["steps"])
    fig = Figure(figsize=(12.3, 8.1), facecolor="white", dpi=95)
    grid = fig.add_gridspec(2, 2, left=0.086, right=0.959, top=0.817, bottom=0.134, wspace=0.48, hspace=0.66)
    speed = fig.add_subplot(grid[0, :])
    counts = fig.add_subplot(grid[1, 0])
    aged = fig.add_subplot(grid[1, 1])
    tag = "Top-8 centering" if settings["top_k"] else "Centering off"
    fig.text(0.052, 0.932, "Big Mochi training at two rollout age limits", color=INK, fontsize=19, weight="bold")
    groups = settings["prompts"]
    fig.text(
        0.052,
        0.884,
        f"{tag}   /   {n} updates   /   {settings['refill'].capitalize()} refill   /   {groups} groups of 8",
        color=INK,
        fontsize=11,
    )
    ages = np.arange(limit + 1)
    for run, color, offset, marker in [(low, COOL, -0.204, "o"), (high, WARM, 0.204, "s")]:
        cap = run["settings"]["limit"]
        steps = run["steps"][1:]
        assert [s["step"] for s in steps] == list(range(2, n + 1))
        tokens = np.cumsum([s["tokens"] for s in steps])
        seconds = np.cumsum([s["seconds"] for s in steps])
        speed.plot(
            np.arange(2, n + 1),
            tokens / seconds / 1000,
            color=color,
            lw=2.5,
            label=f"Limit {cap}",
            marker=marker,
            ms=4.5,
        )
        values = run["strata"]["all"]["trained"]
        bins = {int(k): r["n"] for k, r in values["by_age"].items()}
        assert max(bins) <= cap and sum(bins.values()) == values["loss_tokens"]
        counts.bar(ages + offset, [bins.get(a, 0) / 1e6 for a in ages], color=color, width=0.385)
    speed.set_title("Cumulative loss tokens/s since update 2, in thousands", loc="left", pad=10)
    speed.set_xlim(1.65, n + 0.35)
    speed.set_xticks([2, *range(4, n + 1, 4)])
    speed.set_xlabel("Optimizer update", labelpad=8)
    speed.set_ylim(bottom=0)
    counts.axvline(threshold + 0.5, color=INK, lw=1, linestyle=":")
    counts.set_xlabel("Age in policy updates", labelpad=8)
    counts.set_xlim(-0.7, limit + 0.7)
    counts.set_xticks(ages[:: limit // 8])
    counts.set_title("Loss tokens trained, in millions", loc="left", pad=10)
    key = "over" + str(threshold)
    shares = {}
    for family in [*settings["quota"], "all"]:
        values = high["strata"][family]["trained"]
        tail = values["delays"][key]
        assert tail["tokens"] == sum(v["n"] for a, v in values["by_age"].items() if int(a) > threshold)
        shares[family] = tail["tokens"] / values["loss_tokens"]
    order = [*sorted(settings["quota"], key=shares.__getitem__, reverse=True), "all"]
    for i, name in enumerate(order):
        value = shares[name]
        aged.barh(i, value, height=0.6, color=WARM if name != "all" else INK)
        aged.annotate(
            f"{value:.1%}", (value, i), xytext=(5, 0), textcoords="offset points", va="center", color=INK, fontsize=10
        )
    aged.set_yticks(range(len(order)), [LABELS[k] for k in order])
    aged.invert_yaxis()
    aged.set_xlim(0, max(0.05, max(shares.values()) * 1.22))
    aged.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    aged.set_title(f"Share older than {threshold} at limit {limit}", loc="left", pad=10)
    for ax in (speed, counts, aged):
        ax.grid(axis="x" if ax is aged else "y", color="#E2E9EF")
        ax.set_axisbelow(True)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#ABBBC8")
        ax.tick_params(length=0, pad=7, labelsize=10, colors=INK)
    fig.legend(loc="upper right", bbox_to_anchor=(0.975, 0.969), ncol=2, frameon=False, fontsize=11)
    fig.text(
        0.052,
        0.023,
        "Speed excludes evaluation. The lower charts use all updates and count only tokens included in the loss.",
        fontsize=10,
        color="#49637B",
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("records", nargs=2, type=Path)
    args = parser.parse_args()
    records = [json.loads(p.read_bytes()) for p in args.records]
    assert all(not r["partial"] for r in records)
    with mpl.rc_context(
        {"font.family": "DejaVu Sans", "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.labelcolor": INK}
    ):
        plot(records).savefig(args.output, dpi=155)
