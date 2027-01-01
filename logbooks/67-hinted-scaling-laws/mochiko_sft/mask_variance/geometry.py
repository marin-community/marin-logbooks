# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Render the empirical contour crossings and the compute-to-hint conversion implied by each level."""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures import GRID, INK, MAIN, MUTED, OLD, RED, ROOT, sheet
from matplotlib.ticker import PercentFormatter


def draw(prefix):
    cross = pd.read_csv(ROOT / f"{prefix}crossings.csv").query("panel == 'multiple'")
    r = pd.read_csv(ROOT / f"{prefix}rates.csv", index_col=0)
    fit = pd.read_csv(ROOT / f"{prefix}main-point.csv").iloc[-1]
    rate = fit.capability_slope / fit.hint_slope
    names = cross.model.unique()
    x = cross.log_compute.unique()
    fig, (ax, bx) = sheet(
        "How much hint does extra compute replace?",
        f"OlympiadBench   /   {fit.masks} masks per level on Mochiko   /   One archived mask per level for Mochi-SFT",
        "Dots show crossings. Lines connect measured models. No checkpoints were measured in the shaded gap.",
    )
    ax.set_title("Hint needed to hit each accuracy", loc="left", pad=14, weight="bold", fontsize=13)
    ax.axvspan(x[4], x[5], color="#F2F6F7", zorder=-1)
    for target, color in [(0.1, "#6C8192"), (0.2, OLD), (0.3, "#3380B2"), (0.5, MAIN), (0.65, RED), (0.8, "#A75C91")]:
        d = cross[cross.target == target].dropna(subset=["hint"])
        ax.plot(d.log_compute, d.hint, lw=2.3, marker="o", ms=6, color=color)
        end = d.iloc[-1]
        ax.annotate(
            f"{target:.0%}",
            (end.log_compute, end.hint),
            xytext=(7, -4),
            textcoords="offset points",
            weight="bold",
            fontsize=10,
            color=color,
        )
    y = float(cross[(cross.target == 0.5) & (cross.model == "d2048")].hint.iloc[0])
    ax.plot([x[4], x[4] + y / rate], [y, 0], ls="--", lw=1.7, color=MAIN)
    ax.text(x[4] + 0.08, 0.085, "50% at fitted slope", color=MAIN, fontsize=9)
    ax.set_xticks(x, names, fontsize=9)
    ax.set(xlim=(x[0] - 0.14, x[-1] + 0.58), ylim=(0, 1.03), xlabel="Estimated training FLOPs  (log scale)")
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    bx.set_title("Hint saved per tenfold increase in compute", loc="left", pad=14, weight="bold", fontsize=13)
    bx.axhline(rate * 100, color=OLD, ls="--", lw=1.7)
    bx.text(0.025, rate * 100 - 3.5, f"Fit   {rate*100:.1f} points", ha="left", color=OLD, fontsize=10)
    for label, model, color, end in [("d1536 to d2048", "d2048", RED, 8), ("d2048 to Mochi", "Mochi", MAIN, 8)]:
        d = r.loc[[f"{model}_h{i}" for i in range(end + 1)]]
        h = np.arange(end + 1) / 10
        bx.fill_between(h, d.lo.values * 100, d.hi.values * 100, color=color, alpha=0.13, lw=0)
        bx.plot(h, d.estimate * 100, color=color, marker="o", lw=2.4, ms=6, label=label)
    bx.set(xlim=(-0.03, 0.83), ylim=(0, 55), xlabel="Hint on the larger model")
    bx.xaxis.set_major_formatter(PercentFormatter(1, 0))
    bx.set_xticks(np.arange(0, 0.81, 0.2))
    bx.legend(loc="upper right", labelcolor="linecolor", frameon=False, fontsize=10)
    for a in [ax, bx]:
        a.xaxis.labelpad = 11
    fig.text(
        0.055,
        0.013,
        "Dashed lines use the fitted slope. Bands show 95% paired problem bootstrap intervals for these masks.",
        color=MUTED,
        fontsize=9.5,
    )
    fig.savefig(ROOT / f"{prefix}geometry.png", dpi=180)
    plt.close(fig)
    surface = pd.read_csv(ROOT / f"{prefix}surface.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 4.25))
    fig.subplots_adjust(left=0.09, right=0.96, top=0.76, bottom=0.20)
    fig.text(0.075, 0.90, "A weak hint can hurt Mochi-SFT", fontsize=17, weight="bold")
    fig.text(0.075, 0.815, "The measured 40% contour crosses the same model twice.", color=MUTED)
    h = surface.columns.astype(float)[:4]
    acc = surface.loc["Mochi"].values[:4]
    ax.grid(axis="y", color=GRID)
    ax.plot(h, acc, color=INK, lw=2.3, marker="o", ms=7)
    for xx, yy in zip(h, acc, strict=True):
        ax.annotate(f"{yy:.1%}", (xx, yy), xytext=(0, 9), textcoords="offset points", ha="center", weight="bold")
    roots = cross[(cross.model == "Mochi") & (cross.target == 0.4)].all_roots.iloc[0]
    ax.axhline(0.4, color=RED, ls="--")
    for root in map(float, roots.split()):
        ax.scatter(root, 0.4, s=65, color=RED, zorder=5)
        ax.text(root, 0.388, f"{root:.1%}", ha="center", color=RED, weight="bold")
    ax.set_xticks(h, ["No hint", "10%", "20%", "30%"])
    ax.set_yticks([0.36, 0.4, 0.44, 0.48])
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set(ylim=(0.36, 0.5), xlim=(-0.018, 0.32))
    fig.text(
        0.075,
        0.045,
        "Crossings use linear interpolation. The no-hint prompt has a different format.",
        fontsize=9.5,
        color=MUTED,
    )
    fig.savefig(ROOT / f"{prefix}dip.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw(sys.argv[1] if len(sys.argv) > 1 else "")
