"""Headline figure: unhinted accuracy against training compute for one recipe family, with each method's
H = 0 forecast curve extended to the family's largest model and 90% intervals at that model.

Usage: python plot_forecast.py <forecasts_h0.csv> <forecast_curves.json> <family> [<family> ...] <out png>
Each family gets its own row with its own axes.
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

table, curves, out = pd.read_csv(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[-1]
families = sys.argv[3:-1]
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
STYLE = {
    "masking": ("#257de0", "-", "Masking law"),
    "truncation": ("#f47230", "-", "Truncation law"),
    "hinted_ensemble": ("#008a17", "-", "Hinted ensemble"),
    "sigmoid_baseline": ("#666666", "--", "Sigmoid on unhinted scores"),
}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def draw(ax, family):
    c, t = curves[family], table[table["family"] == family].set_index("kind")
    grid = 10 ** np.array(c["grid"])
    for kind, (color, ls, label) in STYLE.items():
        row = t.loc[kind]
        ax.plot(grid, c[kind], ls, color=color, lw=2, label=f"{label}: {row['forecast']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}]")
    cap, obs, half = c["target"]
    for off, (kind, (color, _, _)) in zip(np.linspace(-0.09, 0.09, len(STYLE)), STYLE.items()):
        row = t.loc[kind]
        ax.errorbar([10 ** (cap + off)], [row["forecast"]], yerr=[[row["forecast"] - row["lo"]], [row["hi"] - row["forecast"]]],
                    fmt="D", ms=7, color=color, mec="white", mew=1, capsize=4, lw=1.6)
    xs, ys = zip(*c["rungs"].values())
    ax.plot(10 ** np.array(xs), ys, "o", color=INK, ms=6, label="Fitted rungs, observed")
    ax.errorbar([10 ** cap], [obs], yerr=[half], fmt="*", ms=18, color="#f2a600", mec=INK, mew=0.9, ecolor=INK, capsize=4,
                label=f"{c['target_label']}, observed {obs:.2f}", zorder=5)
    ax.set_xscale("log")
    ax.set_ylabel("unhinted OlympiadBench accuracy")
    ax.set_ylim(-0.02, max(0.7, t["hi"].max() + 0.05))
    ax.grid(color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left", title="Forecast at the target, 90% interval", title_fontsize=9, alignment="left")
    ax.set_title(f"{family} ladder: forecasting {c['target_label']} from {int(t['fitted_rungs'].iloc[0])} smaller rungs", loc="left", fontsize=12, color=INK)


fig, axes = plt.subplots(len(families), 1, figsize=(9.6, 5.0 * len(families)), squeeze=False)
for ax, family in zip(axes[:, 0], families):
    draw(ax, family)
    ax.set_xlabel("training compute (FLOPs)")
fig.tight_layout()
fig.savefig(out, dpi=200)
