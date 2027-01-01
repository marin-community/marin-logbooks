# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Draw the held-out compute curves and within-panel mask comparisons from summary CSVs."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import PercentFormatter
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#152E40", "#536776", "#DBE4E7"
MAIN, RED, OLD = "#007C78", "#BC4F25", "#7466AB"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": GRID,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def sheet(title, detail, footer):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.35))
    fig.subplots_adjust(left=0.065, right=0.965, bottom=0.20, top=0.74, wspace=0.24)
    fig.text(0.055, 0.924, title, fontsize=19, weight="bold")
    fig.text(0.055, 0.865, detail, color=MUTED, fontsize=11)
    fig.text(0.055, 0.048, footer, fontsize=9.5, color=MUTED)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=0.85)
        ax.tick_params(pad=7)
    return fig, axes


def curve(r, x):
    z = r.capability_slope * (x - 20) + r.intercept
    return np.maximum(r.floor, r.lower + (r.upper - r.lower) * expit(z))


def curves(points, cells, labels):
    cfg = json.loads((ROOT / "five.json").read_text())
    x = np.log10([cfg["flops"][name] for name in [*cfg["labels"], cfg["target"]]])
    y = np.r_[cells[cells.hint == 0].accuracy, points[0].actual.iloc[0]]
    names = [*cfg["labels"].values(), "Mochi"]
    fig, axes = sheet(
        "Unhinted forecasts after adding d2048",
        "OlympiadBench   /   655 problems   /   Dots show measured accuracy. The shaded region is beyond the fit.",
        "Zero-hint fits span a 227\xd7 gap in estimated training compute between d2048 and Mochi-SFT.",
    )
    for ax, n in zip(axes, [4, 5], strict=True):
        ax.set_title(f"{n} smaller models   ·   through {names[n-1]}", loc="left", weight="bold", pad=13, fontsize=13)
        ax.axvspan(x[n - 1], x[-1] + 0.84, color="#F2F6F7", zorder=-1)
        ax.set(ylim=(-0.02, 0.83), xlim=(x[0] - 0.2, x[-1] + 0.84), xlabel="Estimated training FLOPs  (log scale)")
        ax.set_xticks(x, names, fontsize=9)
        ax.set_yticks(np.arange(0, 0.81, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.xaxis.labelpad = 11
        ax.scatter(x, y, c=INK, s=44, edgecolor="white", zorder=6)
        xx = np.linspace(x.min(), x.max(), 400)
        for frame, color, label, ls in zip(points, [OLD, MAIN, RED], labels, ["--", "-", "-"], strict=True):
            row = frame[frame.n == n].iloc[0]
            np.testing.assert_allclose(curve(row, x[-1]), row.forecast)
            ax.plot(
                xx,
                curve(row, xx),
                color=color,
                lw=2.4,
                ls=ls,
                label=f"{label}    {row.forecast:.1%}",
                zorder=4 if color == OLD else 3,
            )
        ax.legend(loc="upper left", frameon=False, fontsize=10, handlelength=2.5, labelcolor="linecolor")
        ax.annotate(
            f"{y[-1]:.1%}", (x[-1], y[-1]), xytext=(8, -4), textcoords="offset points", weight="bold", fontsize=10
        )
    return fig


def convergence(summary, old):
    df = summary[(summary.n == 5) & (summary.target == "Mochi")]
    paired = df[df.decodes == 2].sort_values("masks")
    actual = df.actual.iloc[0]
    fig, (ax, bx) = sheet(
        "How much does the choice of mask move the forecast?",
        "Five smaller models → unhinted Mochi-SFT   /   128 paired draws per subset size   /   Fixed solutions",
        "Bars span the middle 90% of draws. The full panel has one estimate with unknown sampling uncertainty.",
    )
    ax.set_title("Forecast with two decodes per mask", loc="left", fontsize=13, pad=14, weight="bold")
    xx = np.arange(len(paired))
    ax.axhline(actual, color=INK, ls=":", lw=1.7)
    ax.axhline(old, color=OLD, ls="--", lw=1.4)
    ax.plot(xx, paired.forecast, color=MAIN, lw=2, marker="o", ms=7)
    ax.vlines(xx, paired.q05, paired.q95, color=MAIN, lw=3)
    for i, r in enumerate(paired.itertuples()):
        ax.text(i, r.q95 + 0.008, f"{r.forecast:.2%}", ha="center", color=MAIN, fontsize=10, weight="bold")
    ax.text(-0.25, actual + 0.005, f"Measured   {actual:.2%}", weight="bold", fontsize=10)
    ax.text(-0.25, old - 0.032, f"Archived 1 \xd7 16   {old:.2%}", color=OLD, fontsize=10)
    ax.set(
        ylim=(0.4, max(0.605, paired.q95.max() + 0.035)),
        xlim=(-0.37, len(xx) - 0.63),
        xlabel="Masks per problem and hint level",
    )
    ax.xaxis.labelpad = 10
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xticks(xx, paired.masks)
    ax.set_yticks(np.arange(0.4, 0.61, 0.04))
    bx.set_title("Same number of decodes, different masks", loc="left", fontsize=13, pad=14, weight="bold")
    bx.axis("off")
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    for x, title in zip(
        [0.03, 0.53, 0.73, 0.975], ["Masks \xd7 decodes", "Forecast", "SD", "Mean |error|"], strict=True
    ):
        bx.text(x, 0.926, title, ha="left" if x < 0.1 else "right", fontsize=10, color=MUTED, weight="bold")
    budgets = sorted(df[df.decodes == 1].masks)
    for j, budget in enumerate(budgets):
        block = df[df.masks * df.decodes == budget].sort_values("masks")
        y = 0.86 - j * 0.26
        bx.axhline(y, color=GRID, lw=1)
        for i, r in enumerate(block.itertuples()):
            line = y - 0.092 - i * 0.096
            color = MAIN if i else INK
            bx.text(0.03, line, f"{r.masks} \xd7 {r.decodes}", color=color, weight="bold")
            for x, value in zip(
                [0.53, 0.73, 0.975], [f"{r.forecast:.2%}", f"{100*r.sd:.2f}", f"{100*r.mae:.2f}"], strict=True
            ):
                bx.text(x, line, value, ha="right", color=color)
    bx.text(0.03, 0.018, "SD and mean absolute error are in percentage points.", fontsize=9, color=MUTED)
    return fig


def draw(prefix):
    points = [
        pd.read_csv(ROOT / f"{arm}-point.csv").query("target == 'Mochi'")
        for arm in ["archive", prefix + "main", prefix + "redact"]
    ]
    cells = pd.read_csv(ROOT / f"{prefix}main-cells.csv")
    summary = pd.read_csv(ROOT / f"{prefix}main-summary.csv")
    k = summary.masks.max()
    labels = ["Archived 1 \xd7 16", f"{k} masks \xd7 2", f"{k} \xd7 2 with redaction"]
    with PdfPages(ROOT / f"{prefix}forecasts.pdf") as pdf:
        for name, fig in [
            ("curves", curves(points, cells, labels)),
            ("convergence", convergence(summary, points[0].forecast.iloc[-1])),
        ]:
            fig.savefig(ROOT / f"{prefix}{name}.png", dpi=175)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    draw(sys.argv[1] if len(sys.argv) > 1 else "")
