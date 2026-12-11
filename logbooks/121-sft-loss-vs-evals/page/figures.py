"""Static figures for the logbook, drawn from points.csv and pereval_points.csv (run build.py first).

Imported by ../analysis.ipynb; run directly to write ../figures/*.png.
"""

import csv
import os
from collections import defaultdict

import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures")
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {
    "muonh": ("Expert weights on Muon-H", "#257de0"),
    "adam": ("Expert weights on Adam or RMSProp", "#f47230"),
    "nov18": ("Earlier recipe (Adam experts, BF16-stored)", "#00b894"),
    "prod": ("Long-loop SFT stage", "#257de0"),
    "m1123": ("Later Micro210 policy", "#257de0"),
    "mint": ("Earlier Micro210 policy", "#f47230"),
    "mprod": ("Full SFT run", "#257de0"),
    "mfb": ("From-base, 1000 updates", "#f47230"),
    "mother": ("Base, full SFT run and V5 SFT stage", "#00b894"),
}
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
    }
)
XLABEL = "Held-out SFT loss (nats/token)"


def read(path):
    with open(os.path.join(HERE, path)) as f:
        return list(csv.DictReader(f))


def scatter(ax, rows, ykey="y"):
    for r in rows:
        ax.scatter(float(r["x"]), float(r[ykey]), s=26, color=SERIES[r["series"]][1], edgecolor="white", linewidth=0.8, zorder=3)


def legend(fig, keys, y=0.0):
    handles = [plt.Line2D([], [], marker="o", ls="", color=SERIES[k][1], label=SERIES[k][0], markersize=6) for k in keys]
    fig.legend(handles=handles, loc="lower center", ncol=len(keys), frameon=False, bbox_to_anchor=(0.5, y))


def aggregate():
    pts = read("points.csv")
    panels = [
        ("micro", "Snowball one-hour and eight-hour SFT runs: Micro210", "Micro210 score (%)"),
        ("mini", "Snowball one-hour SFT runs: mini-eval", "Mini-eval pooled score (%)"),
        ("mochi_micro", "Mochi: Micro210", "Micro210 score (%)"),
        ("mochi_mini", "Mochi: mini-eval chat", "Mini-eval chat score (%)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4))
    for ax, (panel, title, ylabel) in zip(axes.flat, panels):
        rows = [r for r in pts if r["panel"] == panel]
        scatter(ax, rows)
        if panel == "micro":
            for r in rows:
                if r["r1"] and r["r2"]:
                    ax.plot([float(r["x"])] * 2, [float(r["r1"]), float(r["r2"])], color=SERIES[r["series"]][1], alpha=0.35, lw=1.2, zorder=2)
            rho = spearmanr([float(r["x"]) for r in rows], [float(r["y"]) for r in rows])[0]
            ax.text(0.98, 0.95, f"n = {len(rows)}, Spearman ρ = {rho:.2f}", transform=ax.transAxes, ha="right", va="top", color=INK2)
        if panel.startswith("mochi"):
            nudge = {"5% replay": (5, 5), "20% replay": (5, -10), "Adam banks, 20%": (5, 6), "long-context": (5, -10)}
            for r in rows:
                off = next((v for k, v in nudge.items() if k in r["label"]), (5, 3))
                ax.annotate(r["label"].replace(", step 1000", ""), (float(r["x"]), float(r["y"])), xytext=off, textcoords="offset points", fontsize=7, color=INK2)
            keys = sorted({r["series"] for r in rows}, key=list(SERIES).index)
            ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=SERIES[k][1], label=SERIES[k][0], markersize=5) for k in keys], loc="lower right" if panel == "mochi_mini" else "center right", fontsize=7, frameon=False)
        ax.set_title(title, loc="left")
        ax.set_xlabel(XLABEL)
        ax.set_ylabel(ylabel)
    legend(fig, ["muonh", "adam", "nov18"], y=0.0)
    fig.text(0.5, 0.035, "Mochi losses use a different (dropless GB200) scorer; compare within a panel only. Vertical bars span each Snowball checkpoint's two Micro210 runs.", ha="center", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def per_benchmark(suite, title, model="snowball", ncols=5):
    rows = [r for r in read("pereval_points.csv") if r["suite"] == suite and r["model"] == model]
    by = defaultdict(list)
    for r in rows:
        by[r["eval"]].append(r)
    rho = {e: spearmanr([float(r["x"]) for r in v], [float(r["y"]) for r in v])[0] if len(v) >= 4 else float("nan") for e, v in by.items()}
    evals = sorted(by, key=lambda e: (rho[e] != rho[e], rho[e]))
    nrows = -(-len(evals) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 2.05 * nrows + 0.9), sharex=True)
    for ax in axes.flat[len(evals):]:
        ax.set_visible(False)
    for ax, e in zip(axes.flat, evals):
        scatter(ax, by[e])
        unit = "rollouts" if suite == "micro210" else "items"
        sub = f"{max(int(r['items']) for r in by[e])} {unit}" + (f", ρ = {rho[e]:.2f}" if rho[e] == rho[e] else "")
        ax.set_title(f"{e}\n", loc="left")
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
        ax.set_ylim(-2, max(10, 1.08 * max(float(r["y"]) for r in by[e])))
        ax.tick_params(labelsize=7.5)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", color=INK)
    fig.supxlabel(XLABEL, color=INK2, fontsize=9, y=0.045)
    fig.supylabel("Score (%)", color=INK2, fontsize=9)
    legend(fig, sorted({r["series"] for r in rows}, key=list(SERIES).index), y=0.0)
    fig.tight_layout(rect=(0.01, 0.06, 1, 0.98))
    return fig


FIGURES = {
    "aggregate.png": lambda: aggregate(),
    "snowball_micro210_by_source.png": lambda: per_benchmark("micro210", "Snowball: Micro210 score by source (32 checkpoints, mean of two runs)"),
    "snowball_mini_chat.png": lambda: per_benchmark("mini-chat", "Snowball: mini-eval chat benchmarks (10 checkpoints)"),
    "snowball_mini_agent.png": lambda: per_benchmark("mini-agent", "Snowball: mini-eval agent benchmarks (6–40 items each; mostly noise)", ncols=3),
    "mochi_mini_chat.png": lambda: per_benchmark("mini-chat", "Mochi: mini-eval chat benchmarks (4 from-base checkpoints)", model="mochi"),
    "mochi_micro210_by_source.png": lambda: per_benchmark("micro210", "Mochi: Micro210 score by source (base, full SFT run, V5 SFT stage)", model="mochi"),
}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, make in FIGURES.items():
        make().savefig(os.path.join(OUT, name), dpi=160)
