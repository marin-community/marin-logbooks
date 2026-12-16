"""Hint curves for one recipe family: accuracy by hint level, one line per model, truncation and masking panels.

Usage: python plot_hint_curves.py <dir with fit_families.py> <score dir> <out dir>
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, sys.argv[1])
import fit_families as f

scores, out = f.load(Path(sys.argv[2])), Path(sys.argv[3])
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
RAMP = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
for fam in f.FAMILIES:
    rungs = [m for m in fam.flops if not m.startswith(("mochi", "snowball"))]
    big = [m for m in fam.flops if m.startswith(("mochi", "snowball"))]
    ramp = [RAMP[round(i)] for i in np.linspace(1, len(RAMP) - 1, len(rungs))]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, method in zip(axes, f.METHODS):
        for color, model in list(zip(ramp, rungs)) + [(INK, m) for m in big]:
            rows = scores[(scores["model"] == model) & scores["method"].isin(["none", method])]
            cell = rows.groupby("hint")["rate"].agg(["mean", "std", "count"])
            half = 1.96 * cell["std"].fillna(0) / np.sqrt(cell["count"])
            if len(cell) > 1:
                ax.plot(cell.index, cell["mean"], "--" if model in big else "-", marker="o", ms=3.5, lw=1.8, color=color, label=fam.labels[model])
                ax.fill_between(cell.index, cell["mean"] - half, cell["mean"] + half, color=color, alpha=0.12, lw=0)
            else:
                ax.errorbar(cell.index, cell["mean"], yerr=half, fmt="*", ms=13, color="#f2a600", mec=INK, ecolor=INK, capsize=3, label=f"{fam.labels[model]} (unhinted only)")
        ax.set_title(method.capitalize(), loc="left", fontsize=10, color=INK)
        ax.set_xlabel("hint level H (0 = unhinted)")
        ax.set_xticks(f.HINTS)
        ax.grid(color=GRID, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("OlympiadBench accuracy (655 problems, 95% CI)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", ncol=2 if len(rungs) > 6 else 1)
    fig.suptitle(f"{fam.name}: hinted OlympiadBench by hint level", fontsize=11, x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(out / f"hint_curves_{fam.name.lower()}.png", dpi=180)
    plt.close(fig)
