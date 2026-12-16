"""Plot the SFT-to-RL change on each of the 23 mini evaluations, separately for each model."""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mini_scores import AGENT, CHAT

ADAM, MUONH = "#2a78d6", "#eb6834"


def paired(table):
    """Rows of (name, items, adam_sft, adam_rl, muonh_sft, muonh_rl), sorted by mean change."""
    rl = {r[0]: r for r in table["rl"]}
    rows = [(n, k, a, rl[n][2], m, rl[n][3]) for n, k, a, m in table["sft"]]
    return sorted(rows, key=lambda r: (r[3] - r[2]) + (r[5] - r[4]))


def arrows(ax, rows, lo, hi, color):
    for i, r in enumerate(rows):
        s, e = r[lo], r[hi]
        ax.scatter([s], [i], facecolors="white", edgecolors=color, linewidths=1.6, s=42, zorder=3)
        if abs(e - s) > 1e-9:
            ax.annotate("", xy=(e, i), xytext=(s, i), arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2, "shrinkA": 3, "shrinkB": 0})
        else:
            ax.scatter([e], [i], color=color, s=16, zorder=4)


blocks = [(paired(CHAT), "Chat evaluations (17)"), (paired(AGENT), "Agent evaluations (6)")]
fig, ax = plt.subplots(2, 3, figsize=(15, 8.2), sharey="row", sharex="col",
                       gridspec_kw={"width_ratios": [1, 1, 1], "height_ratios": [17, 6], "hspace": .16})
for row, (rows, label) in enumerate(blocks):
    y = list(range(len(rows)))
    arrows(ax[row][0], rows, 2, 3, ADAM)
    arrows(ax[row][1], rows, 4, 5, MUONH)
    ax[row][2].barh([i + .19 for i in y], [r[3] - r[2] for r in rows], height=.36, color=ADAM, label="Adam expert weights")
    ax[row][2].barh([i - .19 for i in y], [r[5] - r[4] for r in rows], height=.36, color=MUONH, label="MuonH expert weights")
    ax[row][2].axvline(0, color="#333", lw=.8)
    ax[row][0].set_yticks(y)
    ax[row][0].set_yticklabels([f"{r[0]}  (n={r[1]})" for r in rows])
    ax[row][0].set_ylim(-.7, len(rows) - .3)
    ax[row][0].set_ylabel(label, fontsize=10)
    for a in ax[row]:
        a.grid(axis="x", alpha=.25)
        a.spines[["top", "right"]].set_visible(False)
    for a in ax[row][:2]:
        a.set_xlim(-.03, .8)
ax[0][0].set_title("Adam: SFT (open circle) → after RL (arrow head)", color=ADAM, fontsize=11)
ax[0][1].set_title("MuonH: SFT (open circle) → after RL (arrow head)", color=MUONH, fontsize=11)
ax[0][2].set_title("Change from RL (after RL − SFT)", fontsize=11)
ax[0][2].legend(frameon=False, loc="lower right")
ax[1][0].set_xlabel("score")
ax[1][1].set_xlabel("score")
ax[1][2].set_xlabel("change in score")
fig.suptitle("Mini (marin-2026-11-30): change from 100 RL updates on each evaluation — Exp7 SFT step 1679 vs best RL checkpoint", fontsize=12, y=.985)
fig.subplots_adjust(left=.225, right=.985, top=.92, bottom=.07, wspace=.07)
fig.savefig(sys.argv[1], dpi=140)
for rows, label in blocks:
    n = len(rows)
    da = [r[3] - r[2] for r in rows]
    dm = [r[5] - r[4] for r in rows]
    cnt = lambda d: (sum(x > 1e-9 for x in d), sum(abs(x) <= 1e-9 for x in d), sum(x < -1e-9 for x in d))
    print(label, "adam mean", round(sum(da) / n, 3), cnt(da), "muonh mean", round(sum(dm) / n, 3), cnt(dm))
