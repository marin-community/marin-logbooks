"""Held-out SFT loss vs width for two LR arms, forecast to the large model. One figure per ladder.

m25: Mochi rule LR (1x = 1% of peak Muon) vs the optimal LR (parabola minimum of the flat sweep) -> Mochi hero d6144.
sf:  fixed (mochi-aligned) recipe only. Adam = Muon at its best Muon LR vs the best grid point -> Snowball d2560.
The baseline arm is a power law in width; the optimal arm is the baseline minus a power law for the gain.
Usage: plot_forecast.py m25|sf <out.png>
"""

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from plot_parabolas import LADDERS, MULTS, fit, rows  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
FRACS = [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]
RATIOS = [0.0625, 0.2308, 0.5, 1.0]
SPEC = {
    "m25": dict(title="Mix25 → Mochi hero", base="Mochi rule LR (1% of peak)", opt="optimal LR",
                target=LADDERS["m25"]["target"]),
    "sf": dict(title="Snowflake → Snowball", base="Adam = Muon, best Muon LR", opt="best Muon × Adam",
               target=LADDERS["sf"]["target"]),
}


def best(xs: np.ndarray, ys: np.ndarray) -> float:
    """Parabola minimum if bracketed by the measured LRs, else (or where lower) the best measured point."""
    f = fit(xs, ys)
    return min(f[2], ys.min()) if f and xs.min() <= f[1] <= xs.max() else ys.min()


def m25_arms():
    cfg = LADDERS["m25"]
    out = []
    for w, one_x in cfg["one_x"].items():
        pts = [(math.log2(m * one_x), rows[("m25", cfg["label"].format(w=w, m=f"{m:g}"))]["sft_mix"])
               for m in MULTS if ("m25", cfg["label"].format(w=w, m=f"{m:g}")) in rows]
        xs, ys = map(np.array, zip(*pts))
        out.append((w, rows[("m25", cfg["label"].format(w=w, m="1"))]["sft_mix"], best(xs, ys)))
    return out


def sf_arms():
    out = []
    for w in (512, 768, 1024):
        per_ratio = {}
        for r in RATIOS:
            pts = [(math.log2(f), rows[("sf", f"g_sf_d{w}_mf{f:g}_ar{r:.3g}")]["sft_mix"])
                   for f in FRACS if ("sf", f"g_sf_d{w}_mf{f:g}_ar{r:.3g}") in rows]
            if len(pts) >= 5:
                per_ratio[r] = best(*map(np.array, zip(*pts)))
        if len(per_ratio) == len(RATIOS):
            out.append((w, per_ratio[1.0], min(per_ratio.values())))
    return out


def power_fit(ws, ls):
    b, a = np.polyfit(np.log(ws), np.log(ls), 1)
    return b, lambda x: np.exp(a + b * np.log(x))


def main() -> None:
    key, out = sys.argv[1], Path(sys.argv[2])
    spec = SPEC[key]
    data = m25_arms() if key == "m25" else sf_arms()
    ws = np.array([d[0] for d in data])
    base = np.array([d[1] for d in data])
    opt = np.array([d[2] for d in data])
    tname, tw = spec["target"]
    span = np.geomspace(ws.min() * 0.9, tw * 1.1, 60)
    b_base, base_curve = power_fit(ws, base)
    b_gap, gap_curve = power_fit(ws, np.maximum(base - opt, 1e-4))
    base_pred, gap_pred = float(base_curve(tw)), float(gap_curve(tw))

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.plot(ws, base, "o", color=ORANGE, ms=8, zorder=3)
    ax.plot(ws, opt, "o", color=BLUE, ms=8, zorder=3)
    if len(ws) >= 3:  # Two rungs cannot pin a power law for both the level and the gain.
        ax.plot(span, base_curve(span), "--", color=ORANGE, lw=1.6)
        ax.plot(span, base_curve(span) - gap_curve(span), "--", color=BLUE, lw=1.6)
        ax.plot([tw], [base_pred], "*", color=ORANGE, ms=16, zorder=4)
        ax.plot([tw], [base_pred - gap_pred], "*", color=BLUE, ms=16, zorder=4)
        ax.annotate(f"{base_pred:.3f}", (tw, base_pred), xytext=(-10, 8), textcoords="offset points", ha="right",
                    color=ORANGE, fontsize=11, fontweight="bold")
        ax.annotate(f"{base_pred - gap_pred:.3f}", (tw, base_pred - gap_pred), xytext=(-10, -16),
                    textcoords="offset points", ha="right", color=BLUE, fontsize=11, fontweight="bold")
    else:
        ax.plot(ws, base, "-", color=ORANGE, lw=1.2)
        ax.plot(ws, opt, "-", color=BLUE, lw=1.2)
        ax.axvline(tw, color="#9ca3af", lw=1, ls=":")
        ax.text(tw, 0.5, "forecast\nawaits d1024 ", transform=ax.get_xaxis_transform(), ha="right", va="center",
                color="#6b7280", fontsize=10)
    ax.plot([], [], "o--", color=ORANGE, label=spec["base"])
    ax.plot([], [], "o--", color=BLUE, label=spec["opt"])
    for w, b, o in data:
        ax.annotate(f"−{b - o:.3f}", (w, (b + o) / 2), xytext=(6, 0), textcoords="offset points", fontsize=9,
                    color="#555", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = list(ws) + [tw]
    ax.set_xticks(ticks, [f"d{int(t)}" for t in ticks])
    ax.minorticks_off()
    # A log axis spanning less than a decade labels only 10^0; label the losses themselves.
    low, high = ax.get_ylim()
    yticks = [t for t in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5) if low <= t <= high]
    ax.set_yticks(yticks, [f"{t:g}" for t in yticks])
    ax.set_xlabel("Model width")
    ax.set_ylabel("Held-out SFT loss")
    ax.set_title(f"{spec['title']} ({tname.split()[-1]})", loc="left", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=10, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(key, [(w, round(b, 4), round(o, 4)) for w, b, o in data], f"pred base {base_pred:.3f} gain {gap_pred:.3f}")


if __name__ == "__main__":
    main()
