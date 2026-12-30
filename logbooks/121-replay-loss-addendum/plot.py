"""Plot SFT loss and replay loss against Micro210 and mini-eval, and print every statistic quoted.

points.csv is an unmodified copy of page/points.csv from codex/121-sft-loss-vs-evals at 4532f00a5d.
Run: uv run --no-project --with matplotlib --with scipy python plot.py
"""

import csv
from itertools import pairwise, permutations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from scipy.stats import pearsonr, rankdata, spearmanr

HERE = Path(__file__).parent
# Colours and marks follow the #121 page: circle = 150 updates, square = 500 updates.
COLOR = {"muonh": "#257de0", "adam": "#f47230", "nov18": "#00b894"}
NAME = {
    "muonh": "Expert weights on Muon-H",
    "adam": "Expert weights on Adam or RMSProp",
    "nov18": "Earlier recipe (Adam, BF16-stored)",
}
PLATE = {"fc": "white", "ec": "none", "pad": 1.5}  # keeps gridlines from crossing text
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SNOWBALL_BASE_REPLAY = 0.856
plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "font.size": 11, "text.color": INK})


def load():
    rows = list(csv.DictReader((HERE / "points.csv").open()))
    for r in rows:
        for k in ("x", "xr", "y", "r1", "r2"):
            r[k] = float(r[k]) if r[k] else None
    return rows


def stats(points, key):
    """n, Pearson r, Spearman rho and a two-sided permutation p-value for rho (exact for n <= 8)."""
    points = [p for p in points if p[key] is not None]
    x, y = np.array([p[key] for p in points]), np.array([p["y"] for p in points])
    n, rho = len(x), spearmanr(x, y)[0]
    rx, ry = rankdata(x), rankdata(y)
    if n <= 8:
        perms = np.array(list(permutations(ry)))
    else:
        perms = np.random.default_rng(0).permuted(np.tile(ry, (200_000, 1)), axis=1)
    null = (perms - ry.mean()) @ (rx - rx.mean()) / (n * rx.std() * ry.std())
    return n, pearsonr(x, y)[0], rho, float((np.abs(null) >= abs(rho) - 1e-9).mean())


def style(ax, title, sub, xlabel, xlim, ylim, xticks, yticks):
    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
    ax.set_yticklabels([f"{t}%" for t in yticks])
    ax.set_xlabel(xlabel, color=INK2, labelpad=8)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, length=3, color=AXIS)
    ax.tick_params(axis="y", length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.text(0, 1.105, title, transform=ax.transAxes, fontsize=13, fontweight="bold")
    ax.text(0, 1.04, sub, transform=ax.transAxes, fontsize=10.5, color=INK2)


def dot(ax, p, key, size=62):
    marker = "s" if p["updates"] == "500" else "o"
    if p["r1"] is not None:
        ax.plot([p[key]] * 2, [p["r1"], p["r2"]], color=COLOR[p["series"]], lw=1.5, alpha=0.45, zorder=3)
    ax.scatter(p[key], p["y"], s=size, marker=marker, color=COLOR[p["series"]], edgecolor="white", lw=1.3, zorder=5)


def band(ax, x0, x1, y0, y1, face):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=face, ec="none", zorder=0))


def undertrained(p):
    return p["series"] == "muonh" and p["updates"] == "150" and "100x" not in p["label"]


def micro_chart(micro):
    adam = [p for p in micro if p["series"] == "adam"]
    cluster = [p for p in micro if undertrained(p)]
    assert len(cluster) == 8 and all(p["x"] > 0.60 for p in cluster)
    assert all(p["x"] < 0.60 for p in micro if not undertrained(p))
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 7))
    fig.subplots_adjust(left=0.05, right=0.985, top=0.75, bottom=0.10, wspace=0.13)
    fig.text(
        0.05,
        0.955,
        "Micro210: SFT loss separates two clusters; replay loss orders only the Adam runs",
        fontsize=17,
        fontweight="bold",
    )
    yt = [20, 30, 40, 50, 60]
    style(
        a,
        "Held-out SFT loss",
        "32 checkpoints. Score is the mean of two Micro210 runs; bars show both runs.",
        "Held-out SFT loss (nats per token)",
        (0.40, 0.85),
        (20, 62),
        np.arange(0.40, 0.86, 0.05),
        yt,
    )
    style(
        b,
        "Replay loss (held-out pretraining text)",
        "30 checkpoints. Two of the 32 have no replay loss on record.",
        "Replay loss (nats per token)",
        (0.848, 0.892),
        (20, 62),
        np.arange(0.85, 0.891, 0.01),
        yt,
    )
    band(a, 0.615, 0.832, 20.6, 36.5, "#e6f0fc")
    band(a, 0.412, 0.603, 41.8, 60.2, "#f3f3f3")
    band(b, 0.8519, 0.8576, 20.6, 36.5, "#e6f0fc")
    for ax, key in ((a, "x"), (b, "xr")):
        for p in micro:
            if p[key] is not None:
                dot(ax, p, key)
    n, r, rho, _ = stats(micro, "x")
    a.text(
        0.832, 60, f"All {n}: R² = {r * r:.2f}, ρ = {rho:+.2f}", ha="right", va="top", fontweight="bold", bbox=PLATE
    )
    good = [p for p in micro if p["x"] < 0.60]
    n, r, rho, _ = stats(good, "x")
    a.text(0.832, 57.3, f"Below 0.60 ({n}): R² = {r * r:.2f}, ρ = {rho:+.2f}", ha="right", va="top")
    n, r, rho, _ = stats(adam, "x")
    a.text(0.832, 54.6, f"Adam or RMSProp only ({n}): ρ = {rho:+.2f}", ha="right", va="top")
    a.text(
        0.7235,
        37.3,
        "Undertrained: 8 one-hour Muon-H runs\nat 1× expert learning rate",
        ha="center",
        va="bottom",
        bbox=PLATE,
    )
    a.text(0.412, 39.2, "SFT loss below 0.60: 24 runs", ha="left", va="top")
    n, r, rho, pv = stats(micro, "xr")
    b.text(0.8915, 39.2, f"All {n}: ρ = {rho:+.2f} (wrong sign)", ha="right", va="top")
    n, r, rho, pv = stats(adam, "xr")
    b.text(
        0.8915,
        36.6,
        f"Adam or RMSProp only ({n}): ρ = {rho:.2f}, p = {pv:.3f}",
        ha="right",
        va="top",
        fontweight="bold",
    )
    pts = [p for p in adam if p["xr"] is not None]
    slope, icpt = np.polyfit([p["xr"] for p in pts], [p["y"] for p in pts], 1)
    xs = np.array([min(p["xr"] for p in pts), max(p["xr"] for p in pts)])
    b.plot(xs, slope * xs + icpt, color=COLOR["adam"], lw=2, alpha=0.55, zorder=2)
    b.text(
        0.8581,
        25.3,
        "The same 8 undertrained runs:\nreplay loss stays near the base (0.856),\nbut scores are lowest",
        va="center",
    )
    b.annotate("Muon-H, 100× LR", (0.8897, 52.2), (0, 14), textcoords="offset points", ha="right", fontsize=10)
    b.annotate("Adam on all weights", (0.8804, 49.97), (0, -28), textcoords="offset points", ha="left", fontsize=10)
    b.annotate("RMSProp-style", (0.8719, 49.57), (0, -23), textcoords="offset points", ha="center", fontsize=10)
    h = [Line2D([], [], marker="o", ls="", color=COLOR[s], ms=8, label=NAME[s]) for s in ("muonh", "adam", "nov18")]
    h += [
        Line2D([], [], marker=m, ls="", mfc="none", mec=INK2, ms=8, label=t)
        for m, t in (("o", "150 updates (1 h)"), ("s", "500 updates (8 h)"))
    ]
    fig.legend(
        handles=h,
        loc="upper left",
        bbox_to_anchor=(0.043, 0.94),
        ncol=5,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.6,
    )
    fig.savefig(HERE / "micro210-two-clusters.png", dpi=150, facecolor="white")


def sweep_chart(sweep):
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.subplots_adjust(left=0.05, right=0.985, top=0.75, bottom=0.10, wspace=0.13)
    fig.text(
        0.05,
        0.955,
        "Snowball learning-rate sweep: the best mini-eval score sits at the lowest replay loss",
        fontsize=17,
        fontweight="bold",
    )
    yt = [0, 5, 10, 15, 20, 25]
    style(
        axes[0],
        "Held-out SFT loss",
        "The lowest SFT loss (ringed) picks a learning rate that is too high.",
        "Held-out SFT loss (nats per token)",
        (0.455, 0.665),
        (0, 28),
        np.arange(0.48, 0.67, 0.04),
        yt,
    )
    style(
        axes[1],
        "Replay loss (held-out pretraining text)",
        "The lowest replay loss (ringed) picks the best score for each optimizer.",
        "Replay loss (nats per token)",
        (0.77, 1.20),
        (0, 28),
        np.arange(0.80, 1.2, 0.05),
        yt,
    )
    order = {"adam": ["0.3x", "1x", "3x", "10x"], "muonh": ["1x", "10x", "100x", "300x"]}
    offset = {  # label offsets in points: (SFT panel, replay panel)
        ("adam", "0.3x"): ((10, 6), (10, 6)),
        ("adam", "1x"): ((-10, 6), (11, 3)),
        ("adam", "3x"): ((11, 3), (10, 6)),
        ("adam", "10x"): ((10, -14), (0, -20)),
        ("muonh", "1x"): ((0, -20), (0, -20)),
        ("muonh", "10x"): ((11, 4), (-12, -4)),
        ("muonh", "100x"): ((-12, -10), (0, -32)),
        ("muonh", "300x"): ((0, -20), (0, -20)),
    }
    for col, (ax, key) in enumerate(zip(axes, ("x", "xr"))):
        for s, lrs in order.items():
            pts = [next(p for p in sweep if p["series"] == s and p["label"].endswith(f"at {lr}")) for lr in lrs]
            for p, q in pairwise(pts):
                ax.annotate(
                    "",
                    (q[key], q["y"]),
                    (p[key], p["y"]),
                    zorder=2,
                    arrowprops={
                        "arrowstyle": "-|>,head_width=0.28,head_length=0.55",
                        "color": COLOR[s],
                        "lw": 1.8,
                        "alpha": 0.6,
                        "shrinkA": 6,
                        "shrinkB": 7,
                    },
                )
            low = min(pts, key=lambda p: p[key])
            ax.scatter(low[key], low["y"], s=230, facecolor="none", edgecolor=INK, lw=1.5, zorder=6)
            for lr, p in zip(lrs, pts):
                dot(ax, p, key, 80)
                dx, dy = offset[s, lr][col]
                ax.annotate(
                    f"{'Adam' if s == 'adam' else 'Muon-H'} {lr.replace('x', '×')}",
                    (p[key], p["y"]),
                    (dx, dy),
                    textcoords="offset points",
                    ha="left" if dx > 5 else "right" if dx < -5 else "center",
                    fontsize=10.5,
                    zorder=7,
                )
        n, _, rho, pv = stats(sweep, key)
        ax.text(
            1,
            0.985,
            f"All {n}: ρ = {rho:.2f}, p = {pv:.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontweight="bold",
            bbox=PLATE,
        )
        active = [p for p in sweep if p["label"] != "Muon-H banks at 1x"]
        n, _, rho, pv = stats(active, key)
        ax.text(
            1,
            0.865,
            f"Without undertrained Muon-H 1× ({n}): ρ = {rho:.2f}, p = {pv:.{3 if pv < 0.01 else 2}f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
    h = [
        Line2D([], [], marker="o", ls="-", lw=1.8, color=COLOR[s], ms=8, label=NAME[s].replace(" or RMSProp", ""))
        for s in ("adam", "muonh")
    ]
    h.append(Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=13, label="Lowest loss for that optimizer"))
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.043, 0.945), ncol=3, frameon=False, columnspacing=1.8)
    fig.text(
        0.985,
        0.915,
        "Arrows: rising expert learning rate. 150 updates, one run per point.",
        ha="right",
        va="center",
        color=INK2,
    )
    fig.savefig(HERE / "snowball-lr-sweep.png", dpi=150, facecolor="white")


def main():
    rows = load()
    micro = [p for p in rows if p["panel"] == "micro"]
    sweep = [p for p in rows if p["panel"] == "mini" and p["xr"] is not None]
    mochi = [p for p in rows if p["panel"] == "mochi_mini"]
    by = lambda s, pts: [p for p in pts if p["series"] == s]
    groups = {
        "Micro210, all": micro,
        "Micro210, SFT loss < 0.60": [p for p in micro if p["x"] < 0.60],
        "Micro210, Adam or RMSProp": by("adam", micro),
        "Micro210, Adam or RMSProp with replay loss": [p for p in by("adam", micro) if p["xr"]],
        "Micro210, 'Adam banks' runs only": [p for p in by("adam", micro) if p["label"].startswith("Adam banks")],
        "Micro210, Muon-H": by("muonh", micro),
        "Micro210, earlier recipe": by("nov18", micro),
        "LR sweep, all": sweep,
        "LR sweep, without Muon-H 1x": [p for p in sweep if p["label"] != "Muon-H banks at 1x"],
        "LR sweep, Adam": by("adam", sweep),
        "LR sweep, Muon-H": by("muonh", sweep),
        "Mochi mini-eval chat": mochi,
    }
    print("| Group | Loss | n | Pearson r | R² | Spearman ρ | permutation p |\n|---|---|---:|---:|---:|---:|---:|")
    for name, pts in groups.items():
        for key, loss in (("x", "SFT"), ("xr", "replay")):
            n, r, rho, pv = stats(pts, key)
            print(f"| {name} | {loss} | {n} | {r:+.2f} | {r * r:.2f} | {rho:+.2f} | {pv:.4f} |")
    micro_chart(micro)
    sweep_chart(sweep)


if __name__ == "__main__":
    main()
