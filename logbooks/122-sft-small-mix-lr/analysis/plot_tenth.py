"""Mix25 SFT LR sweep at a tenth of the SFT budget with 10% replay, against the full-budget sweep. Mix25 only.

Writes sweeps.png, optimum.png, forecast.png, retention.png into <outdir> and prints the fitted numbers.
Usage: plot_tenth.py <outdir>
"""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).parent
WINDOW = 0.04
ONE_X = {512: 2.6317e-4, 768: 1.5819e-4, 1024: 1.0190e-4, 1536: 6.0786e-5}
HERO_W, HERO_RULE = 6144, 3.29e-5
FULL_MULTS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
TENTH_MULTS = [1, 2, 4, 8, 16, 32, 64, 128]
BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#8b93a1", "#374151"
R = {r["label"]: r for r in map(json.loads, open(HERE / "m25t_summaries.jsonl"))}


def fit(xs, ys):
    """Quadratic in log2(LR) near the minimum. Falls back to the minimum and its two neighbours when the windowed fit
    puts the vertex outside the measured bracket (a one-sided window on a steep-walled curve)."""
    i = int(np.argmin(ys))
    mask = ys <= ys.min() + WINDOW
    three = np.zeros_like(mask)
    three[max(i - 1, 0):i + 2] = True
    for m in (mask, three):
        if m.sum() < 3:
            continue
        a, b, c = np.polyfit(xs[m], ys[m], 2)
        xv = -b / (2 * a) if a > 0 else math.inf
        if xs[max(i - 1, 0)] <= xv <= xs[min(i + 1, len(xs) - 1)]:
            return (a, b, c), xv, c - b * b / (4 * a), m
    raise ValueError("no bracketed parabola")


def sweep(w, kind, metric="sft_mix"):
    label, mults = ("t2_d{w}_lr{m}x", TENTH_MULTS) if kind == "tenth" else ("d{w}_lr{m}x", FULL_MULTS)
    pts = [(m, R[label.format(w=w, m=f"{m:g}")][metric]) for m in mults if label.format(w=w, m=f"{m:g}") in R]
    ms, ys = map(np.array, zip(*pts))
    return ms, ys


def power(ws, vs):
    b, a = np.polyfit(np.log(ws), np.log(vs), 1)
    return b, lambda x: np.exp(a + b * np.log(x))


def main():
    out = Path(sys.argv[1])
    widths = list(ONE_X)
    res = {}
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.4))
    for ax, w in zip(axes, widths):
        for kind, color, name in (("full", GREY, "full budget, 20% replay"), ("tenth", BLUE, "10% budget, 10% replay")):
            ms, ys = sweep(w, kind)
            xs = np.log2(ms)
            (a, b, c), xv, yv, mask = fit(xs, ys)
            ax.plot(ms, ys, "o", color=color, ms=6, zorder=3, label=name)
            grid = np.linspace(xs[mask].min() - 0.5, xs[mask].max() + 0.5, 80)
            ax.plot(2**grid, a * grid**2 + b * grid + c, color=color, lw=2, zorder=2)
            ax.plot([2**xv], [min(yv, ys.min())], "v", color=color, ms=11, mec="white", zorder=5)
            res[(w, kind)] = dict(mult=2**xv, lr=2**xv * ONE_X[w], best=min(yv, ys.min()), rule=ys[list(ms).index(1)],
                                  grid_best=float(ms[np.argmin(ys)]))
        base = R[f"t2_d{w}_base"]["sft_mix"]
        ax.axhline(base, color=INK, lw=1, ls=":")
        ax.text(0.98, base, "no SFT ", transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=9, color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.25, 1, 4, 16, 64], ["¼×", "1×", "4×", "16×", "64×"])
        lo = res[(w, "full")]["best"]
        ax.set_ylim(lo - 0.02, base + 0.05)
        ax.set_title(f"d{w}", loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel("SFT learning rate, multiple of the Mochi rule")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Held-out SFT loss (nats / token)")
    axes[0].legend(fontsize=9, frameon=False, loc="lower left")
    fig.suptitle("Mix25: held-out SFT loss vs learning rate, two SFT budgets (▼ = parabola minimum)", x=0.01, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "sweeps.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Optimal LR vs width, both budgets: as a multiple of the Mochi rule, and in absolute terms extrapolated to the hero.
    fig, (axm, ax) = plt.subplots(1, 2, figsize=(14.5, 5.0))
    span = np.geomspace(480, HERO_W * 1.1, 60)
    ws = np.array(widths)
    hero = {}
    for kind, color, name in (("full", GREY, "full budget, 20% replay"), ("tenth", BLUE, "10% budget, 10% replay")):
        mults = np.array([res[(w, kind)]["mult"] for w in widths])
        lrs = np.array([res[(w, kind)]["lr"] for w in widths])
        slope, curve = power(ws, lrs)
        gm = float(np.exp(np.log(mults).mean()))
        hero[kind] = (float(curve(HERO_W)), slope, gm * HERO_RULE)
        axm.plot(ws, mults, "o-", color=color, ms=8, lw=1.6, label=name)
        for w, m in zip(ws, mults):
            axm.annotate(f"{m:.0f}×", (w, m), xytext=(0, 9 if kind == "full" else -17), textcoords="offset points",
                         ha="center", color=color, fontsize=10)
        ax.plot(ws, lrs, "o", color=color, ms=8, zorder=3, label=f"{name}: LR* ∝ width^{slope:.2f}")
        ax.plot(span, curve(span), "--", color=color, lw=1.6)
        ax.plot([HERO_W], [curve(HERO_W)], "*", color=color, ms=16, zorder=4)
        ax.annotate(f"{curve(HERO_W):.1e}", (HERO_W, curve(HERO_W)), xytext=(-12, 8 if kind == "full" else -16),
                    textcoords="offset points", ha="right", color=color, fontsize=11, fontweight="bold")
    t_const = hero["tenth"][2]
    ax.plot([HERO_W], [t_const], "D", color=BLUE, ms=9, mfc="white", mew=2, zorder=4)
    ax.annotate(f"12× rule: {t_const:.1e}", (HERO_W, t_const), xytext=(-12, -14), textcoords="offset points", ha="right",
                color=BLUE, fontsize=11, fontweight="bold")
    rule = np.array([ONE_X[w] for w in widths])
    ax.plot(list(ws) + [HERO_W], list(rule) + [HERO_RULE], "o-", color=ORANGE, ms=7, lw=1.4, label="Mochi rule LR (1% of peak)")
    axm.axhline(1, color=ORANGE, lw=1.4); axm.text(ws[0], 1.08, "Mochi rule", color=ORANGE, fontsize=10)
    axm.set_xscale("log"); axm.set_yscale("log", base=2)
    axm.set_yticks([1, 2, 4, 8, 16, 32], ["1×", "2×", "4×", "8×", "16×", "32×"]); axm.set_ylim(0.8, 40)
    axm.set_xticks(list(ws), [f"d{w}" for w in widths]); axm.minorticks_off()
    axm.set_xlabel("Model width"); axm.set_ylabel("Optimal SFT LR, multiple of the Mochi rule")
    axm.set_title("Optimum relative to the rule", loc="left", fontsize=12, fontweight="bold")
    axm.grid(alpha=0.3, which="both"); axm.legend(fontsize=10, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.22))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(list(ws) + [HERO_W], [f"d{w}" for w in widths] + ["hero d6144"]); ax.minorticks_off()
    ax.set_xlabel("Model width"); ax.set_ylabel("Peak SFT learning rate")
    ax.set_title("Absolute optimum, extrapolated to the Mochi hero", loc="left", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=9.5, frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig(out / "optimum.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    # Loss forecast on the new mix: rule LR vs optimal LR.
    fc = {}
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    span = np.geomspace(480, HERO_W * 1.1, 60)
    base = np.array([res[(w, "tenth")]["rule"] for w in widths]); opt = np.array([res[(w, "tenth")]["best"] for w in widths])
    b_base, base_curve = power(ws, base); b_gap, gap_curve = power(ws, base - opt)
    fc = dict(rule=float(base_curve(HERO_W)), gain=float(gap_curve(HERO_W)), gain_slope=b_gap)
    ax.plot(ws, base, "o", color=ORANGE, ms=8, zorder=3, label="Mochi rule LR (1% of peak)")
    ax.plot(ws, opt, "o", color=BLUE, ms=8, zorder=3, label="optimal LR")
    ax.plot(span, base_curve(span), "--", color=ORANGE, lw=1.6); ax.plot(span, base_curve(span) - gap_curve(span), "--", color=BLUE, lw=1.6)
    ax.plot([HERO_W], [fc["rule"]], "*", color=ORANGE, ms=16, zorder=4); ax.plot([HERO_W], [fc["rule"] - fc["gain"]], "*", color=BLUE, ms=16, zorder=4)
    ax.annotate(f"{fc['rule']:.3f}", (HERO_W, fc["rule"]), xytext=(-10, 8), textcoords="offset points", ha="right", color=ORANGE, fontsize=11, fontweight="bold")
    ax.annotate(f"{fc['rule'] - fc['gain']:.3f}", (HERO_W, fc["rule"] - fc["gain"]), xytext=(-10, -16), textcoords="offset points", ha="right", color=BLUE, fontsize=11, fontweight="bold")
    for w, b, o in zip(ws, base, opt):
        ax.annotate(f"−{b - o:.3f}", (w, (b + o) / 2), xytext=(6, 0), textcoords="offset points", fontsize=9, color="#555", va="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(list(ws) + [HERO_W], [f"d{w}" for w in widths] + ["hero d6144"]); ax.minorticks_off()
    ax.set_yticks([0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.3], ["0.25", "0.3", "0.4", "0.5", "0.7", "1.0", "1.3"])
    ax.set_xlabel("Model width"); ax.set_ylabel("Held-out SFT loss (nats / token)")
    ax.set_title("Mix25 → Mochi hero: 10% SFT budget, 10% replay", loc="left", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=10, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(out / "forecast.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    # Retention: replay loss minus base vs multiplier, 10% budget.
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    shades = ["#9ec5f4", "#5a9de8", "#257de0", "#184f94"]
    ret = {}
    for w, color in zip(widths, shades):
        ms, ys = sweep(w, "tenth", "replay")
        d = ys - R[f"t2_d{w}_base"]["replay"]
        ax.plot(ms, d, "o-", color=color, lw=1.8, ms=5, label=f"d{w}")
        m_opt = res[(w, "tenth")]["mult"]
        ret[w] = float(np.interp(math.log2(m_opt), np.log2(ms), d))
        ax.plot([m_opt], [ret[w]], "v", color=color, ms=11, mec="white", zorder=5)
    ax.set_xscale("log", base=2); ax.set_yscale("symlog", linthresh=0.02)
    ax.set_xticks(TENTH_MULTS, [f"{m}×" for m in TENTH_MULTS])
    ax.set_yticks([0, 0.01, 0.02, 0.1, 0.3, 1, 3], ["0", "0.01", "0.02", "0.1", "0.3", "1", "3"])
    ax.set_ylim(0, 4)
    ax.set_xlabel("SFT learning rate, multiple of the Mochi rule"); ax.set_ylabel("Replay loss above the base model (nats / token)")
    ax.set_title("Mix25, 10% budget: what the learning rate costs in retention (▼ = SFT-loss optimum)", loc="left", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=10, frameon=False, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "retention.png", dpi=140, bbox_inches="tight"); plt.close(fig)

    for w in widths:
        for kind in ("full", "tenth"):
            r = res[(w, kind)]
            allm = sweep(w, kind, "all_mix") if kind == "tenth" else None
            extra = f" combined-best {allm[0][np.argmin(allm[1])]:g}x ({allm[1].min():.4f}; rule {allm[1][0]:.4f})" if allm else ""
            print(f"d{w} {kind:5s} mult* {r['mult']:.1f} lr* {r['lr']:.2e} frac_peak {r['mult']:.1f}% rule {r['rule']:.4f} best {r['best']:.4f} gain {r['rule']-r['best']:.4f} grid_best {r['grid_best']:g}x{extra}")
        print(f"   base {R[f't2_d{w}_base']['sft_mix']:.4f} replay@opt +{ret[w]:.3f}")
    fr = np.array([res[(w, "tenth")]["mult"] for w in widths])
    print("tenth mult geo-mean", round(float(np.exp(np.log(fr).mean())), 1), "-> hero", f"{np.exp(np.log(fr).mean()) * HERO_RULE:.2e}")
    fr = np.array([res[(w, "full")]["mult"] for w in widths])
    print("full mult geo-mean", round(float(np.exp(np.log(fr).mean())), 1), "-> hero", f"{np.exp(np.log(fr).mean()) * HERO_RULE:.2e}")
    print("hero LR*", {k: (f"{v[0]:.2e}", round(float(v[1]), 2), f"{v[0]/HERO_RULE:.1f}x rule") for k, v in hero.items()})
    print("forecast", {k: round(v, 3) for k, v in fc.items()})
    # holdout check: fit d512-d1024, predict d1536
    for kind in ("full", "tenth"):
        lrs = np.array([res[(w, kind)]["lr"] for w in widths])
        _, c = power(ws[:3], lrs[:3]); print(kind, "holdout d1536 pred", f"{c(1536):.2e}", "measured", f"{lrs[3]:.2e}")


main()
