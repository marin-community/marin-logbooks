"""Plot the #125 Mix25 runs for one recipe: held-out SFT loss after SFT / before against width, one panel per budget
tier, three data seeds, per-seed power-law forecasts to the hero, and the measured hero value.

Usage: m25_plot.py <dir with score CSVs> <out.png> [--running d1536-u1380-s1,...]
Points with no score file are drawn hollow at the seed-mean fit: "running" if listed, otherwise "not launched".
"""

import argparse
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from m25_table import HERO_BASE, HERO_M1, HERO_WIDTH, TIERS, WIDTHS, sft_loss

SEED_COLORS = ("#2a78d6", "#eb6834", "#1baf7c")
TIER_TITLES = {"0.5x": "Half tier", "1x": "Short tier", "2x": "Double tier", "full": "Full SFT budget"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=pathlib.Path)
    parser.add_argument("out", type=pathlib.Path)
    parser.add_argument("--recipe", default="m1")
    parser.add_argument("--running", default="")
    args = parser.parse_args()
    running = set(filter(None, args.running.split(",")))
    base = {w: sft_loss(args.scores / f"h_d{w}_base.csv") for w in WIDTHS}

    def ratio(w: int, n: int, seed: int) -> float | None:
        path = args.scores / f"{args.recipe}-d{w}-u{n}-s{seed}.csv"
        if not path.exists() and args.recipe == "m1" and seed == 0 and n == dict(zip(WIDTHS, TIERS["full"]))[w]:
            path = args.scores / f"h_d{w}_lr1x.csv"
        return sft_loss(path) / base[w] if path.exists() else None

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.9), sharey=True)
    measured = HERO_M1 / HERO_BASE
    span = np.geomspace(450, 7200, 60)
    for ax, (tier, updates) in zip(axes, TIERS.items()):
        forecasts = []
        for seed, color in enumerate(SEED_COLORS):
            values = [ratio(w, n, seed) for w, n in zip(WIDTHS, updates)]
            have = [(w, v) for w, v in zip(WIDTHS, values) if v is not None]
            jitter = 1 + 0.018 * (seed - 1)
            if have:
                ax.plot([w * jitter for w, _ in have], [v for _, v in have], "o", color=color, ms=6.5, mec="white", mew=0.8, zorder=3)
            if len(have) >= 3:
                slope, intercept = np.polyfit(np.log([w for w, _ in have]), np.log([v for _, v in have]), 1)
                complete = len(have) == len(WIDTHS)
                ax.plot(span, np.exp(intercept + slope * np.log(span)), "-" if complete else ":", color=color, lw=1.1, alpha=0.75)
                forecast = float(np.exp(intercept + slope * np.log(HERO_WIDTH)))
                ax.plot([HERO_WIDTH * jitter], [forecast], "*", color=color, ms=13 if complete else 10, mec="white" if complete else color,
                        mfc=color if complete else "none", zorder=4)
                if complete:
                    forecasts.append(forecast)
                for w, n, v in zip(WIDTHS, updates, values):
                    if v is None:
                        state = "running" if f"d{w}-u{n}-s{seed}" in running else "not launched"
                        y = float(np.exp(intercept + slope * np.log(w)))
                        ax.plot([w * jitter], [y], "s" if state == "running" else "x", color=color, ms=8, mfc="none", mew=1.5, zorder=3)
        ax.plot([HERO_WIDTH], [measured], "D", color="#222", ms=8, mfc="#f2c94c", mew=1.2, zorder=5)
        ax.annotate(f"measured {measured:.3f}", (HERO_WIDTH, measured), textcoords="offset points", xytext=(-8, 9), ha="right", fontsize=9)
        note = f"forecast {np.mean(forecasts):.3f}" + (f" ± {np.std(forecasts, ddof=1):.3f}" if len(forecasts) > 1 else "") if forecasts else "forecast pending"
        note += f" ({len(forecasts)} complete seed{'s' if len(forecasts) != 1 else ''})"
        ax.set_title(f"{TIER_TITLES[tier]}: {' / '.join(str(n) for n in updates)} updates", loc="left", fontsize=10.5, fontweight="bold")
        ax.text(0.03, 0.04, note, transform=ax.transAxes, fontsize=9.5)
        ax.set_xscale("log")
        ax.set_xticks([*WIDTHS, HERO_WIDTH])
        ax.set_xticklabels([f"d{w}" for w in WIDTHS] + ["d6144"], fontsize=9)
        ax.minorticks_off()
        ax.set_xlim(430, 8200)
        ax.grid(axis="y", color="#ddd", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Model width")
    axes[0].set_ylabel("Held-out SFT loss after SFT ÷ before")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, mec="white", ms=7, label=f"seed {i}, scored") for i, c in enumerate(SEED_COLORS)]
    handles += [
        plt.Line2D([], [], marker="s", ls="", color="#555", mfc="none", mew=1.5, ms=8, label="still training (drawn on the fit)"),
        plt.Line2D([], [], marker="x", ls="", color="#555", mew=1.5, ms=8, label="not launched (drawn on the fit)"),
        plt.Line2D([], [], marker="*", ls="", color="#555", mec="white", ms=13, label="d6144 forecast, all four rungs"),
        plt.Line2D([], [], marker="*", ls="", color="#555", mfc="none", ms=10, label="d6144 forecast, three rungs (provisional)"),
        plt.Line2D([], [], marker="D", ls="", color="#222", mfc="#f2c94c", ms=8, label="Mochi measured, full 10.05 SFT"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("Mix25 ladder, recipe M1 (Mochi rule, restored optimizer, 20% replay), on Mochi's held-out set", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    fig.savefig(args.out, dpi=150)


if __name__ == "__main__":
    main()
