# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Separate the compute-to-hint conversion from the approximation of the d2048 response curve."""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from figures import INK, MAIN, OLD, RED, ROOT, curve, sheet
from matplotlib.ticker import PercentFormatter


def draw(prefix):
    a = pd.read_csv(ROOT / f"{prefix}surface.csv", index_col=0)
    x = pd.read_csv(ROOT / f"{prefix}crossings.csv").log_compute.unique()
    h = np.array(a.columns, dtype=float)
    y = a.loc["d2048"].to_numpy()
    assert np.all(np.diff(y) > 0)
    fit = pd.read_csv(ROOT / f"{prefix}main-point.csv").iloc[-1]
    rate = fit.capability_slope / fit.hint_slope
    actual = a.iloc[-1, 0]
    needed = np.interp(actual, y, h)
    assumed = rate * (x[-1] - x[-2])
    assert 0 < needed < assumed < 1
    equivalent = np.interp(assumed, h, y)
    np.testing.assert_allclose(curve(fit, x[-1]), fit.forecast)
    breakdown = pd.Series(
        dict(
            actual=actual,
            forecast=fit.forecast,
            required_hint=needed,
            assumed_hint=assumed,
            empirical_at_assumed=equivalent,
            conversion_pp=100 * (equivalent - actual),
            curve_fit_pp=100 * (fit.forecast - equivalent),
            total_pp=100 * (fit.forecast - actual),
        )
    )
    print(breakdown)
    breakdown.to_csv(ROOT / f"{prefix}endpoint.csv", header=["value"])
    fig, (ax, bx) = sheet(
        "Where the unhinted forecast goes wrong",
        f"Five-model fit   /   {fit.masks} masks per level on Mochiko   /   Mochi-SFT evaluated without hints",
        "Left, the solid line joins equal scores across an unobserved gap. Dashes show the fitted slope.",
    )
    ax.set_title("What matches unhinted Mochi-SFT?", loc="left", pad=14, fontsize=13, weight="bold")
    bx.set_title("Read both hints on the d2048 curve", loc="left", pad=14, fontsize=13, weight="bold")
    for z, color, style, label in [(assumed, RED, "--", "Fit implies"), (needed, MAIN, "-", "Measured match")]:
        ax.plot(x[-2:], [z, 0], color=color, lw=2.4, ls=style, marker="o", ms=7)
        ax.annotate(
            f"{label}   {z:.1%}", (x[-2], z), xytext=(10, 6), textcoords="offset points", color=color, weight="bold"
        )
    ax.scatter([x[-1]], [0], color=INK, s=60, zorder=6)
    ax.set_xticks(x[-2:], ["d2048", "Mochi-SFT"])
    ax.set(
        xlim=(x[-2] - 0.13, x[-1] + 0.17), ylim=(-0.03, 0.8), xlabel="Estimated training compute   (227-fold increase)"
    )
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    ax.text(0.48, 0.66, f"{100*(assumed-needed):.1f} excess hint points", transform=ax.transAxes, color=RED, fontsize=10)
    ax.text(0.84, 0.17, f"{actual:.1%}", transform=ax.transAxes, weight="bold")
    bx.plot(h, y, lw=2.2, marker="o", color=INK, label="Measured d2048")
    hh = np.linspace(0.3, 0.9, 160)
    f = fit.lower + (fit.upper - fit.lower) / (
        1 + np.exp(-(fit.capability_slope * (x[-2] - 20) + fit.hint_slope * hh + fit.intercept))
    )
    bx.plot(hh, f, color=OLD, ls="--", lw=1.8, label="Fitted d2048")
    for z, v, color in [(needed, actual, MAIN), (assumed, equivalent, RED)]:
        bx.plot([0.32, z, z], [v, v, 0.18], color=color, ls=":", lw=1.6)
        bx.scatter(z, v, color=color, s=72, edgecolor="white", zorder=4)
        bx.text(0.338, v + 0.016, f"{v:.1%}", color=color, weight="bold")
    bx.set(xlim=(0.32, 0.87), ylim=(0.18, 0.77), xlabel="Fraction of solution visible to d2048")
    bx.set_xticks([needed, assumed], [f"{needed:.1%}", f"{assumed:.1%}"])
    bx.legend(frameon=False, loc="upper left", fontsize=10)
    bx.text(
        0.97, 0.055, f"Fit predicts {fit.forecast:.1%}", transform=bx.transAxes, color=OLD, ha="right", weight="bold"
    )
    for axis in (ax, bx):
        axis.yaxis.set_major_formatter(PercentFormatter(1, 0))
        axis.xaxis.labelpad = 10
    fig.savefig(ROOT / f"{prefix}endpoint.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw(sys.argv[1] if len(sys.argv) > 1 else "")
