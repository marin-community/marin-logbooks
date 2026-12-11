"""Per-rung LR sweeps for every recipe, each with its parabola fit, plus each recipe's optimum vs width.

One figure per ladder. x = peak Muon LR (absolute). Usage: plot_recipes.py sf|m25 <out.png>
"""

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_parabolas import LADDERS, MULTS, fit, rows  # noqa: E402

ORANGE, GREY = "#f47230", "#6b7280"
RATIO_COLORS = {0.0625: "#9ec5f4", 0.2308: "#5a9de8", 0.5: "#2463c4", 1.0: "#0b2d6b"}
RATIO_NAMES = {0.0625: "1/16", 0.2308: "1/4.33", 0.5: "1/2", 1.0: "1"}
FRACS = [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]
PEAK = {
    "sf": {512: 0.00531021298065282, 768: 0.003274504088117046, 1024: 0.004394876054490523},
    "m25": {w: x * 100 for w, x in LADDERS["m25"]["one_x"].items()},
}
TITLE = {"sf": "Snowflake", "m25": "Mix25"}
FLAT_NAME = {"sf": "old Snowflake recipe (Adam = Muon)", "m25": "Mochi recipe (Adam = Muon)"}
GRID_NAME = {"sf": "Adam/Muon = {r}", "m25": "Mochi recipe, Adam/Muon = {r}"}


def grid_label(key, w, f, r):
    return f"g_sf_d{w}_mf{f:g}_ar{r:.3g}" if key == "sf" else f"g_m25_d{w}_lr{f * 100:g}x_ar{r:g}"


def series(key, w):
    """(name, color, log2 LRs, losses) for each recipe that has at least 3 points at this width."""
    cfg = LADDERS[key]
    out = []
    flat = [(math.log2(m * cfg["one_x"][w]), rows[(key, cfg["label"].format(w=w, m=f"{m:g}"))]["sft_mix"])
            for m in MULTS if (key, cfg["label"].format(w=w, m=f"{m:g}")) in rows]
    if key == "m25":  # The flat Snowflake sweep used the old, superseded recipe.
        out.append((FLAT_NAME[key], ORANGE, *map(np.array, zip(*flat))))
    for r, color in RATIO_COLORS.items():
        pts = [(math.log2(f * PEAK[key][w]), rows[(key, grid_label(key, w, f, r))]["sft_mix"])
               for f in FRACS if (key, grid_label(key, w, f, r)) in rows]
        if len(pts) >= 3:
            out.append((GRID_NAME[key].format(r=RATIO_NAMES[r]), color, *map(np.array, zip(*pts))))
    return out


def main() -> None:
    key, out = sys.argv[1], Path(sys.argv[2])
    widths = [w for w in LADDERS[key]["one_x"] if series(key, w)]
    fig = plt.figure(figsize=(4.3 * len(widths), 9.4))
    gs = fig.add_gridspec(2, len(widths), height_ratios=[1.15, 1], hspace=0.38, wspace=0.26)
    optima: dict[str, list] = {}
    colors: dict[str, str] = {}
    handles = {}
    for col, w in enumerate(widths):
        ax = fig.add_subplot(gs[0, col])
        allys = []
        for name, color, xs, ys in series(key, w):
            allys.extend(ys)
            (h,) = ax.plot(2 ** xs, ys, "o", color=color, ms=4.5, zorder=3)
            handles[name] = h
            colors[name] = color
            f = fit(xs, ys)
            # Keep a parabola only if its vertex lies inside the measured LR range.
            if not f or not xs.min() <= f[1] <= xs.max():
                # No bracketed minimum: mark the lowest measured point (hollow) as a bound on the optimum.
                i = int(np.argmin(ys))
                ax.plot([2 ** xs[i]], [ys[i]], "v", color=color, ms=9, mfc="white", zorder=4)
                optima.setdefault(name, []).append((w, 2 ** xs[i], False))
                continue
            (a, b, c), xv, yv, mask = f
            g = np.linspace(xs[mask].min() - 0.5, xs[mask].max() + 0.5, 80)
            ax.plot(2 ** g, a * g**2 + b * g + c, color=color, lw=1.8, zorder=2)
            ax.plot([2**xv], [yv], "v", color=color, ms=9, mec="white", zorder=4)
            optima.setdefault(name, []).append((w, 2**xv, True))
        if key == "m25":
            recipe = LADDERS[key]["one_x"][w]
            ax.axvline(recipe, color=GREY, lw=1, ls=":", zorder=1)
            ax.text(recipe, 1.0, " 1×", transform=ax.get_xaxis_transform(), color=GREY, fontsize=9, va="bottom")
        ax.set_xscale("log")
        lo, hi = min(allys), min(np.percentile(allys, 80), 1.2 * min(allys))
        ax.set_ylim(lo - 0.12 * (hi - lo), hi)
        ax.set_title(f"d{w}", loc="left", fontsize=13, fontweight="bold", pad=14)
        ax.set_xlabel("Peak Muon LR")
        if col == 0:
            ax.set_ylabel("Held-out SFT loss")
        ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, :])
    for name, pts in optima.items():
        ws, lrs, fitted = map(np.array, zip(*pts))
        ax.plot(ws, lrs, "-", color=colors[name], lw=1.5)
        ax.plot(ws[fitted], lrs[fitted], "v", color=colors[name], ms=9)
        ax.plot(ws[~fitted], lrs[~fitted], "v", color=colors[name], ms=9, mfc="white")
    if key == "m25":
        for w in widths:
            ax.plot([w], [LADDERS[key]["one_x"][w]], "o", color=GREY, ms=6, mfc="none")
        ax.plot([], [], "o", color=GREY, mfc="none", label="Mochi rule LR (1×)")
    ax.plot([], [], "v", color=GREY, label="parabola minimum")
    if any(not ok for pts in optima.values() for _, _, ok in pts):
        ax.plot([], [], "v", color=GREY, mfc="white", label="lowest measured point (no bracketed minimum)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(widths, [f"d{w}" for w in widths])
    ax.minorticks_off()
    ax.set_xlabel("Model width")
    ax.set_ylabel("Optimal peak Muon LR")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    fig.legend([handles[n] for n in handles], list(handles), loc="upper center", ncol=min(5, len(handles)),
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(f"{TITLE[key]}: SFT LR sweeps" + (" by recipe" if key == "m25" else " (fixed recipe) by Adam/Muon ratio"), x=0.01, ha="left", fontsize=15, y=0.995)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    for name, pts in optima.items():
        print(name, [(w, f"{lr:.2e}", ok) for w, lr, ok in pts])


if __name__ == "__main__":
    main()
