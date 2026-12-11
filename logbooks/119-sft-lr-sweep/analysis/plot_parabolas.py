"""Per-width parabola fits of held-out SFT loss vs log2(LR), and the optimum's power law in width.

One figure per ladder (never mixed). Top row: each rung's flat-multiplier sweep with the fitted parabola and its
minimum. Bottom: LR* vs width on log axes with a power-law fit, extrapolated to the large model.
Fit: quadratic in log2(LR) over the points within WINDOW nats of the measured minimum (at least 3, nearest first),
because the curves rise gently below the optimum and steeply above it.
Usage: plot_parabolas.py sf|m25 <out.png>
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
MULTS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#6b7280"
LADDERS = {
    "sf": dict(
        title="Snowflake (original recipe, flat multiplier, 10% of SFT stage)",
        label="v4_d{w}_s10_lr{m}x",
        one_x={512: 4.8037e-5, 768: 2.9622e-5, 1024: 1.9878e-5},
        target=("Snowball d2560", 2560),
    ),
    "m25": dict(
        title="Mix25 (Mochi recipe, flat multiplier, 18.8 SFT tokens / active param)",
        label="d{w}_lr{m}x",
        one_x={512: 2.6317e-4, 768: 1.5819e-4, 1024: 1.0190e-4, 1536: 6.0786e-5},
        target=("hero d6144", 6144),
        actual=("Mochi SFT LR", 3.29e-5),
    ),
}
rows = {(r["ladder"], r["label"]): r for r in map(json.loads, open(HERE / "summaries.jsonl"))}
# Snowflake d1024 ran the fixed recipe without the global clip (it runs out of memory on one node), under g_sfnc labels.
rows.update({(k[0], k[1].replace("g_sfnc_", "g_sf_")): v for k, v in list(rows.items()) if k[1].startswith("g_sfnc_")})


def fit(xs: np.ndarray, ys: np.ndarray):
    """Quadratic through the points near the minimum. Returns (coeffs, x*, y*, mask) or None."""
    order = np.argsort(np.abs(xs - xs[np.argmin(ys)]))
    mask = ys <= ys.min() + WINDOW
    if mask.sum() < 3:
        mask = np.zeros_like(mask)
        mask[order[:3]] = True
    a, b, c = np.polyfit(xs[mask], ys[mask], 2)
    if a <= 0:
        return None
    xv = -b / (2 * a)
    return (a, b, c), xv, c - b * b / (4 * a), mask


def main() -> None:
    key, out = sys.argv[1], Path(sys.argv[2])
    cfg = LADDERS[key]
    widths = list(cfg["one_x"])
    fig = plt.figure(figsize=(4.2 * len(widths), 8.6))
    gs = fig.add_gridspec(2, len(widths), height_ratios=[1, 1.05], hspace=0.42, wspace=0.28)
    optima = []
    for col, w in enumerate(widths):
        ax = fig.add_subplot(gs[0, col])
        pts = [(math.log2(m * cfg["one_x"][w]), rows[(key, cfg["label"].format(w=w, m=f"{m:g}"))]["sft_mix"])
               for m in MULTS if (key, cfg["label"].format(w=w, m=f"{m:g}")) in rows]
        xs, ys = map(np.array, zip(*pts))
        ax.plot(2 ** xs, ys, "o", color=GREY, ms=5, zorder=3, label="measured")
        f = fit(xs, ys)
        if f:
            (a, b, c), xv, yv, mask = f
            ax.plot(2 ** xs[mask], ys[mask], "o", color=BLUE, ms=6, zorder=4, label="used in fit")
            grid = np.linspace(xs[mask].min() - 0.6, xs[mask].max() + 0.6, 100)
            ax.plot(2 ** grid, a * grid**2 + b * grid + c, color=BLUE, lw=2, zorder=2, label="parabola")
            ax.axvline(2**xv, color=ORANGE, lw=1.4, ls="--", zorder=1)
            ax.annotate(f"LR* {2**xv:.2g}", (2**xv, ys.min()), xytext=(4, 10), textcoords="offset points",
                        color=ORANGE, fontsize=10, fontweight="bold")
            optima.append((w, 2**xv))
        ax.set_xscale("log")
        lo, hi = ys.min(), np.percentile(ys, 75)
        ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.set_title(f"d{w}", loc="left", fontsize=12, fontweight="bold")
        ax.set_xlabel("Peak SFT learning rate")
        if col == 0:
            ax.set_ylabel("Held-out SFT loss")
            ax.legend(fontsize=8, frameon=False, loc="upper left")
        ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, :])
    ws, lrs = map(np.array, zip(*optima))
    ax.plot(ws, lrs, "o", color=BLUE, ms=8, zorder=3, label="per-width LR* (parabola minimum)")
    for w, lr in optima:
        ax.annotate(f"d{w}", (w, lr), xytext=(6, 4), textcoords="offset points", fontsize=10)
    tname, tw = cfg["target"]
    slope, icpt = np.polyfit(np.log(ws), np.log(lrs), 1)
    resid = np.log(lrs) - (icpt + slope * np.log(ws))
    span = np.geomspace(ws.min() * 0.85, tw * 1.15, 50)
    ax.plot(span, np.exp(icpt + slope * np.log(span)), color=BLUE, lw=1.6, ls="--",
            label=f"power law: LR* ∝ width^{slope:+.2f} (rms log residual {np.sqrt(np.mean(resid**2)):.2f})")
    pred = math.exp(icpt + slope * math.log(tw))
    ax.plot([tw], [pred], "*", color=ORANGE, ms=16, zorder=4, label=f"extrapolated to {tname}: {pred:.2g}")
    if "actual" in cfg:
        name, lr = cfg["actual"]
        ax.plot([tw], [lr], "s", color=GREY, ms=9, zorder=4, label=f"{name}: {lr:.2g} (1% of peak)")
    if key == "m25":
        held = [(w, lr) for w, lr in optima if w != 1536]
        s2, i2 = np.polyfit(np.log([h[0] for h in held]), np.log([h[1] for h in held]), 1)
        ax.plot([1536], [math.exp(i2 + s2 * math.log(1536))], "x", color=ORANGE, ms=10, mew=2, zorder=4,
                label=f"holdout: d512–d1024 fit predicts d1536 {math.exp(i2 + s2 * math.log(1536)):.2g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Model width (hidden dim)")
    ax.set_ylabel("Optimal peak SFT LR")
    ax.set_title("Optimum vs width", loc="left", fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    fig.suptitle(cfg["title"], x=0.01, ha="left", fontsize=14)
    fig.text(0.01, 0.94, f"Parabola in log2(LR) fit to points within {WINDOW} nats of the measured minimum "
             "(at least 3). Single seed per point. Preliminary: d768 Muon × Adam grids still running.",
             fontsize=9, color="#555")
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(out, [(w, f"{lr:.3g}") for w, lr in optima], f"slope {slope:+.2f}", f"pred {pred:.3g}")


if __name__ == "__main__":
    main()
