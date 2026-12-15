"""Hints that still show the final answer, before and after the fix in marin#12569.

Counts are the output of leak_audit.py on Marin a6e94de824 (before) and 1f29c58668 (after):
421 OlympiadBench problems whose answer has at least three characters.

Usage: python plot_leakage.py <out png>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HINTS = ["H = 0.1", "H = 0.5", "H = 1.0"]
COUNTS = {
    "Truncation": {"before": [1, 3, 71], "after": [0, 0, 1]},
    "Masking": {"before": [39, 129, 263], "after": [0, 0, 1]},
}
POPULATION = 421
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = {"before": "#f47230", "after": "#257de0"}
LABELS = {"before": "Before: exact-spelling redaction, truncation only", "after": "After: answer masked in the reference"}
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
x, width = np.arange(len(HINTS)), 0.36
for ax, (method, counts) in zip(axes, COUNTS.items()):
    for offset, key in ((-width / 2, "before"), (width / 2, "after")):
        bars = ax.bar(x + offset, counts[key], width - 0.03, color=COLORS[key], label=LABELS[key])
        for bar, value in zip(bars, counts[key]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 5, str(value), ha="center", va="bottom", color=INK, fontsize=10)
    ax.set_xticks(x, HINTS)
    ax.set_title(f"{method} hints", loc="left", fontsize=11, color=INK)
    ax.set_ylim(0, 300)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel(f"hints that show the answer (of {POPULATION} problems)")
axes[0].legend(frameon=False, fontsize=9, loc="upper left")
fig.suptitle("Hinted OlympiadBench: hints that still contain the final answer", fontsize=12, x=0.01, ha="left", color=INK)
fig.tight_layout()
fig.savefig(sys.argv[1], dpi=200)
