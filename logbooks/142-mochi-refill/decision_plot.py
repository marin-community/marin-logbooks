# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Show warm throughput by outcome and matched differences in Eval Lite points."""

import argparse
import json
import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

INK = "#152F40"
MUTED = "#465F6E"
TEAL = "#006964"
RUST = "#AF4A18"
GRID = "#D8E3E7"


def plot(panel, outcomes, output):
    names = ["plain8", "plain16", "center8"][: len(panel["arms"])]
    labels = ["Age 8, plain", "Age 16, plain", "Age 8, top-8 centering"][: len(names)]
    assert len(names) in (2, 3) and set(names) == set(outcomes)
    rates = []
    for i, (name, arm) in enumerate(zip(names, panel["arms"], strict=True)):
        s = arm["settings"]
        assert (s["limit"], s["top_k"]) == [(8, 0), (16, 0), (8, 8)][i]
        assert outcomes[name]["attempt"] == arm["attempt"]
        per = outcomes[name]["warm"]["per_second"]
        good, failed = [per[k]["nonzero_tokens"] for k in ("graded", "submission_failure")]
        assert math.isclose(good + failed, per["all"]["nonzero_tokens"])
        rates.append((good, failed))

    fig = Figure(figsize=(13.2, 6.8), dpi=110, facecolor="white")
    fig.text(0.043, 0.908, "Big Mochi   /   Throughput and learning", size=21, weight="bold", color=INK)
    fig.text(
        0.043,
        0.854,
        "SFT step 400407    •    1 learner + 2 inference racks    •    32 updates"
        "    •    Completion refill    •    8 dispatch batches",
        size=11,
        color=MUTED,
    )
    fig.text(0.043, 0.75, "Warm tokens/s with nonzero advantage", size=13, weight="bold", color=INK)
    fig.text(0.535, 0.75, "Eval Lite points relative to plain age 8", size=13, weight="bold", color=INK)
    for x, color, title in ((0.043, TEAL, "Normally graded"), (0.218, RUST, "Model submission failed")):
        fig.add_artist(Rectangle((x, 0.686), 0.013, 0.023, transform=fig.transFigure, color=color))
        fig.text(x + 0.02, 0.689, title, color=MUTED, size=10.5)

    ax = fig.add_axes((0.043, 0.23, 0.414, 0.418))
    ax.set_axis_off()
    ax.set_xlim(0, max(sum(r) for r in rates) * 1.155)
    ax.set_ylim(-0.45, len(rates) - 0.36)
    for i, (label, (good, bad)) in enumerate(zip(labels, rates, strict=True)):
        y = len(rates) - i - 1
        ax.text(0, y + 0.31, label, color=INK, weight="bold", size=11.5)
        for value, left, color in [(good, 0, TEAL), (bad, good, RUST)]:
            ax.barh(y, value, height=0.42, left=left, color=color)
            ax.text(
                left + value / 2, y, f"{value:,.0f}", ha="center", va="center", size=11, weight="bold", color="white"
            )
        ax.annotate(
            f"{good + bad:,.0f}",
            (good + bad, y),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            size=11,
            weight="bold",
        )

    n = len(names) - 1
    target = panel["target_tokens"][-1] / 1e6
    fig.text(0.535, 0.689, f"Final scores and gains at {target:.2f}M trained loss tokens", size=10.5, color=MUTED)
    ax = fig.add_axes((0.648, 0.237, 0.22, 0.424))
    rows = []
    for i, key in enumerate(["high_minus_low", "centered_minus_plain_low"][:n]):
        levels = panel["score_gap_" + key]
        for j, cell in enumerate(
            (levels["before_training"], levels["final_equal_tokens"], panel[key]["final_equal_tokens"])
        ):
            assert cell["matched"] == sum(f["total"] for f in cell["families"].values()) == 100
            rows.append((i, j, cell["mean"], *cell["ci95"]))
    extent = 5 * math.ceil(max(abs(b) for row in rows for b in row[-2:]) / 5)
    ax.set_xlim(-extent, extent)
    ax.set_ylim(-0.6, 4 * n - 0.5)
    ax.spines[:].set_visible(False)
    ax.set_yticks([])
    ax.axvline(0, lw=1.3, color="#798F9B")
    ax.set_xticks([-extent, -extent / 2, 0, extent / 2, extent])
    ax.grid(axis="x", color=GRID, lw=0.75)
    ax.tick_params(axis="x", colors=MUTED, labelsize=10, length=0)
    for i, j, estimate, low, high in rows:
        y = 4 * (n - 1 - i) + 2 - j
        if j == 0:
            ax.text(
                -0.515,
                y + 0.85,
                ["Age 16, plain", "Age 8, centered"][i],
                transform=ax.get_yaxis_transform(),
                color=INK,
                weight="bold",
                size=11.5,
            )
        color = (MUTED, TEAL, INK)[j]
        ax.text(
            -0.515,
            y,
            ("Initial score", "Final score", "Score gain")[j],
            transform=ax.get_yaxis_transform(),
            color=color,
            va="center",
            size=10.5,
        )
        ax.plot([low, high], [y, y], color=color, lw=2.1, solid_capstyle="round")
        ax.plot(estimate, y, "o", color=color, ms=7.8, mec="white", mew=1)
        ax.text(1.055, y, f"{estimate:+.2f}", transform=ax.get_yaxis_transform(), va="center", color=color, size=11)
    fig.text(
        0.043,
        0.113,
        "Left   /   Updates 2 through 32, excluding evaluation and drain time. Rates rounded separately.",
        color=MUTED,
        size=10.5,
    )
    fig.text(
        0.043,
        0.064,
        "Right   /   Paired 95% intervals resample 100 tasks within families."
        " One run per setting with stochastic evaluation.",
        color=MUTED,
        size=10.5,
    )
    fig.savefig(output, dpi=135)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("panel", "outcomes", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    plot(json.loads(args.panel.read_bytes()), json.loads(args.outcomes.read_bytes()), args.output)
