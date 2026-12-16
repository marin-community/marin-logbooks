"""Plot the SFT-to-RL change on each of the 23 mini evaluations, with both models overlaid."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mini_scores import AGENT, CHAT

ADAM, MUONH = "#2a78d6", "#eb6834"
OFFSET = .19


def paired(table):
    """Rows of (name, items, adam_sft, adam_rl, muonh_sft, muonh_rl), sorted by mean change."""
    rl = {r[0]: r for r in table["rl"]}
    rows = [(n, k, a, rl[n][2], m, rl[n][3]) for n, k, a, m in table["sft"]]
    return sorted(rows, key=lambda r: (r[3] - r[2]) + (r[5] - r[4]))


def arrows(ax, rows, lo, hi, color, dy):
    for i, r in enumerate(rows):
        s, e, y = r[lo], r[hi], i + dy
        ax.scatter([s], [y], facecolors="white", edgecolors=color, linewidths=1.6, s=40, zorder=3)
        if abs(e - s) > 1e-9:
            ax.annotate("", xy=(e, y), xytext=(s, y), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2, "shrinkA": 3, "shrinkB": 0})
        else:
            ax.scatter([e], [y], color=color, s=14, zorder=4)


blocks = [(paired(CHAT), "Chat evaluations (17)"), (paired(AGENT), "Agent evaluations (6)")]
fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.2), sharey="row", sharex="col",
                       gridspec_kw={"width_ratios": [1.35, 1], "height_ratios": [17, 6], "hspace": .13})
for row, (rows, label) in enumerate(blocks):
    left, right = ax[row]
    y = list(range(len(rows)))
    arrows(left, rows, 2, 3, ADAM, OFFSET)
    arrows(left, rows, 4, 5, MUONH, -OFFSET)
    right.barh([i + OFFSET for i in y], [r[3] - r[2] for r in rows], height=.36, color=ADAM)
    right.barh([i - OFFSET for i in y], [r[5] - r[4] for r in rows], height=.36, color=MUONH)
    right.axvline(0, color="#333", lw=.8)
    left.set_yticks(y)
    left.set_yticklabels([f"{r[0]}  (n={r[1]})" for r in rows])
    left.set_ylim(-.7, len(rows) - .3)
    left.set_xlim(-.03, .8)
    left.set_ylabel(label, fontsize=10)
    for a in (left, right):
        a.grid(axis="x", alpha=.25)
        a.spines[["top", "right"]].set_visible(False)
        for i in y[:-1]:
            a.axhline(i + .5, color="#eee", lw=.8, zorder=0)
ax[0][0].set_title("Score: SFT (open circle) → after RL (arrow head)", fontsize=11)
ax[0][1].set_title("Change from RL (after RL − SFT)", fontsize=11)
handles = [Line2D([0], [0], color=ADAM, lw=2.5, marker="o", markerfacecolor="white", markeredgewidth=1.6, label="Adam expert weights"),
           Line2D([0], [0], color=MUONH, lw=2.5, marker="o", markerfacecolor="white", markeredgewidth=1.6, label="MuonH expert weights")]
ax[0][0].legend(handles=handles, frameon=False, loc="center right", bbox_to_anchor=(1, .185))
ax[1][0].set_xlabel("score (chat) / fraction of tasks solved (agent)")
ax[1][1].set_xlabel("change in score")
fig.suptitle("Mini (marin-2026-11-30): Exp7 SFT step 1679 → best RL checkpoint, per evaluation", fontsize=12, y=.985)
fig.subplots_adjust(left=.27, right=.985, top=.93, bottom=.06, wspace=.06)
fig.savefig(sys.argv[1], dpi=140)
