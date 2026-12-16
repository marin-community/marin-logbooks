"""Leak-free hint curves per recipe family, and their change against the leaked construction.

One image per family. Top row: leak-free accuracy by hint level. Bottom row: leak-free minus leaked, paired by problem.
Usage: python plot_v2_curves.py <dir with fit_families.py> <leaked dir> <staged v2 dir> <out dir>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, sys.argv[1])
import fit_families as f

old, new, out = f.load(Path(sys.argv[2])), f.load(Path(sys.argv[3])), Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
RAMP = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})


def cells(t, model, method):
    rows = t[(t["model"] == model) & t["method"].isin(["none", method])]
    return rows.pivot_table(index="problem_id", columns="hint", values="rate")


for fam in f.FAMILIES:
    models = [m for m in fam.flops if not m.startswith("mochi")]
    ramp = [RAMP[round(i)] for i in np.linspace(1, len(RAMP) - 1, len(models))]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2), sharex=True, sharey="row")
    for col, method in enumerate(f.METHODS):
        for color, model in zip(ramp, models):
            big = model in ("snowball_base",)
            style = dict(color=INK if big else color, ls="--" if big else "-", lw=1.8, marker="o", ms=3.5)
            a, b = cells(new, model, method), cells(old, model, method)
            mean = a.mean()
            axes[0][col].plot(mean.index, mean.values, label=fam.labels[model], **style)
            diff = (a - b).dropna()
            d, half = diff.mean(), 1.96 * diff.std() / np.sqrt(len(diff))
            axes[1][col].plot(d.index, d.values, **style)
            axes[1][col].fill_between(d.index, (d - half).values, (d + half).values, color=style["color"], alpha=0.12, lw=0)
        axes[0][col].set_title(f"{method.capitalize()}: leak-free accuracy", loc="left", fontsize=10, color=INK)
        axes[1][col].set_title(f"{method.capitalize()}: leak-free minus leaked", loc="left", fontsize=10, color=INK)
        axes[1][col].axhline(0, color=MUTED, lw=0.8)
        axes[1][col].set_xlabel("hint level H (0 = unhinted)")
        axes[1][col].set_xticks(f.HINTS)
        for row in (0, 1):
            axes[row][col].grid(color=GRID, lw=0.6)
            axes[row][col].spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("accuracy (655 problems)")
    axes[1][0].set_ylabel("change in accuracy (95% CI, paired)")
    axes[0][0].legend(frameon=False, fontsize=8, loc="upper left", ncol=2 if len(models) > 6 else 1)
    fig.suptitle(f"{fam.name}: hinted OlympiadBench with the answer masked out of the hints", fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / f"v2_curves_{fam.name.lower()}.png", dpi=180)
    plt.close(fig)
    print("wrote", fam.name)
