# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Summarize the three coordinate and mixture tests using aggregate results."""

import matplotlib.pyplot as plt
import pandas as pd
from figures import GRID, INK, MAIN, MUTED, OLD, RED, ROOT
from matplotlib.ticker import PercentFormatter


def estimates():
    result = []
    for prefix in ["", "markers-"]:
        scores = pd.read_csv(ROOT / f"{prefix}axis-scores.csv")
        for method, arm in [("mask", "eight"), ("surprisal", "eight"), ("relative", "eight"), ("loss", "crossfit")]:
            if prefix and method not in ("surprisal", "relative"):
                continue
            frame = scores[(scores.arm == arm) & (scores.method == method) & scores.largest]
            for row in frame.itertuples():
                result.append([prefix + method, row.n, row.forecast, row.actual])
    mix = pd.read_csv(ROOT / "mixture.csv")
    for r in mix.query("family=='mochiko' and largest and classes==2").itertuples():
        result.append(["mixture", r.n, r.forecast, r.actual])
    df = pd.DataFrame(result, columns=["method", "n", "forecast", "actual"])
    assert len(df) == 28 and df.actual.max() - df.actual.min() < 1e-10
    df["ae_pp"] = 100 * (df.forecast - df.actual).abs()
    df.to_csv(ROOT / "test-comparison.csv", index=False)
    return df


def draw():
    df = estimates()
    actual = df.actual.iloc[0]
    names = {
        "mask": "Original law",
        "surprisal": "Visible surprisal",
        "markers-surprisal": "Raw with markers",
        "relative": "Relative surprisal",
        "markers-relative": "Relative with markers",
        "loss": "Forecasted loss",
        "mixture": "Two classes",
    }
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.2, 6), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.185, right=0.963, bottom=0.21, top=0.735, wspace=0.26)
    fig.text(0.052, 0.92, "Can we forecast unhinted Mochi-SFT more accurately?", fontsize=19, weight="bold")
    fig.text(
        0.052,
        0.855,
        "OlympiadBench    /    655 problems    /    Eight masks per hint level on five smaller models",
        color=MUTED,
    )
    ax.set_title("Five-model forecast", loc="left", weight="bold", pad=16, fontsize=13)
    bx.set_title("Error across all four cutoffs", loc="left", weight="bold", pad=16, fontsize=13)
    ax.axvline(actual, color=INK, ls=":", lw=1.6)
    ax.text(actual, 6.58, f"Actual  {actual:.1%}", ha="center", weight="bold", fontsize=10)
    for i, method in enumerate(names):
        values = df[df.method == method]
        y = 6 - i
        forecast = values[values.n == 5].forecast.iloc[0]
        color = MAIN if i == 0 else OLD if i < 5 else RED
        ax.hlines(y, actual, forecast, color=color, lw=2)
        ax.scatter(forecast, y, s=65, c=color, zorder=4)
        label_x = forecast + 0.018 if forecast > actual else forecast - 0.109
        ax.text(label_x, y, f"{forecast:.1%}", va="center", weight="bold", color=color, fontsize=10)
        error = values.ae_pp.mean()
        bx.barh(y, error, height=0.43, color=color)
        bx.text(error + 0.6, y, f"{error:.2f}", va="center", color=color, fontsize=10, weight="bold")
    ax.set_yticks(range(6, -1, -1), names.values())
    bx.set_yticks([])
    ax.set_xlim(0.08, 0.83)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    bx.set_xlim(0, 38)
    for a in [ax, bx]:
        a.set_ylim(-0.6, 7.05)
        a.grid(axis="x", color=GRID)
        a.set_axisbelow(True)
    ax.set_xlabel("Predicted accuracy", labelpad=9)
    bx.set_xlabel("Mean absolute error (percentage points)", labelpad=9)
    fig.text(
        0.052,
        0.062,
        "Surprisal uses one sampled mask per problem and level. Loss uses separate validation problems in five folds.",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.052,
        0.025,
        "Each cutoff forecasts the same target from the two, three, four or five smallest models.",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(ROOT / "comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    draw()
