"""Mix25 ladder vs Mochi hero on the hero's held-out set: per-rung losses, width power-law forecasts, forecast error."""
import csv, json, sys, collections
from pathlib import Path
import numpy as np

D = Path(sys.argv[1]); OUT = sys.argv[2] if len(sys.argv) > 2 else None
WIDTHS = [512, 768, 1024, 1536]; HERO = 6144
MULTS = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
hero = {n: json.load(open(D / f"{n}.json"))["metrics"] for n in ("base", "final")}
HERO_M = {"sft": {n: hero[n]["eval_dropless/sft/loss"] for n in hero}, "replay": {n: hero[n]["eval_dropless/replay/loss"] for n in hero}}

def load(label):
    p = D / "scores" / f"{label}.csv"
    if not p.exists(): return None
    agg = collections.defaultdict(lambda: [0.0, 0.0])
    for r in csv.DictReader(open(p)):
        s = r["set"].replace("|trunc", ""); k = "sft" if s.startswith("sft/") else "replay"
        for key in (k, s): agg[key][0] += float(r["nll"]); agg[key][1] += float(r["tokens"])
    return {k: a / b for k, (a, b) in agg.items()}

S = {w: {arm: load(f"h_d{w}_{arm}") for arm in ["base"] + [f"lr{m:g}x" for m in MULTS]} for w in WIDTHS}

def parab_min(xs, ys):
    xs, ys = np.array(xs), np.array(ys); i = int(ys.argmin())
    keep = ys <= ys.min() + 0.04
    if keep.sum() >= 3 and 0 < i < len(ys) - 1:
        a, b, c = np.polyfit(xs[keep], ys[keep], 2)
        if a > 0 and xs[keep].min() <= -b / (2 * a) <= xs[keep].max():
            v = -b / (2 * a); return v, min(c - b * b / (4 * a), ys.min())
    return xs[i], ys.min()

def power(ws, ys, w): 
    k, c = np.polyfit(np.log(ws), np.log(ys), 1); return float(np.exp(c + k * np.log(w))), k

rows = {}
for metric in ("sft", "replay"):
    print(f"\n== {metric} loss on the hero held-out set")
    print("rung   base   " + " ".join(f"{m:>6g}x" for m in MULTS))
    for w in WIDTHS:
        print(f"d{w:<5} {S[w]['base'][metric]:.3f}  " + " ".join(f"{S[w][f'lr{m:g}x'][metric]:7.3f}" if S[w][f"lr{m:g}x"] else "      -" for m in MULTS))
arms = {"base": [], "rule": [], "opt": [], "optmult": [], "rule_replay": [], "base_replay": [], "opt_replay": []}
for w in WIDTHS:
    ms = [m for m in MULTS if S[w][f"lr{m:g}x"]]; ys = [S[w][f"lr{m:g}x"]["sft"] for m in ms]
    v, lo = parab_min(np.log2(ms), ys)
    arms["base"].append(S[w]["base"]["sft"]); arms["rule"].append(S[w]["lr1x"]["sft"]); arms["opt"].append(lo); arms["optmult"].append(2 ** v)
    arms["base_replay"].append(S[w]["base"]["replay"]); arms["rule_replay"].append(S[w]["lr1x"]["replay"])
    best = ms[int(np.argmin(ys))]; arms["opt_replay"].append(S[w][f"lr{best:g}x"]["replay"])
print("\noptimal multiplier per rung:", [round(x, 1) for x in arms["optmult"]])
F = {}
for name, meas in (("base", HERO_M["sft"]["base"]), ("rule", HERO_M["sft"]["final"]), ("opt", None), ("base_replay", HERO_M["replay"]["base"]), ("rule_replay", HERO_M["replay"]["final"]), ("opt_replay", None)):
    f, k = power(WIDTHS, arms[name], HERO); f3, _ = power(WIDTHS[:3], arms[name][:3], 1536); F[name] = f
    line = f"{name:12s} ladder {[round(x, 3) for x in arms[name]]} exponent {k:+.2f} -> hero forecast {f:.3f}"
    if meas is not None: line += f" | measured {meas:.3f} | error {f - meas:+.3f} ({(f / meas - 1) * 100:+.0f}%)"
    line += f" | d512-d1024 fit predicts d1536 {f3:.3f} vs {arms[name][3]:.3f}"
    print(line)
# Forecasts anchored on the hero's measured base: ladder ratio and ladder difference, each extrapolated in width.
ratio = np.array(arms["rule"]) / np.array(arms["base"]); rf, rk = power(WIDTHS, ratio, HERO)
print(f"\nrule/base ratio per rung {[round(x, 3) for x in ratio]} -> hero {rf:.3f}; x measured base {HERO_M['sft']['base']:.3f} = {rf * HERO_M['sft']['base']:.3f} vs measured {HERO_M['sft']['final']:.3f}; hero's own ratio {HERO_M['sft']['final'] / HERO_M['sft']['base']:.3f}")
oratio = np.array(arms["opt"]) / np.array(arms["rule"]); of, _ = power(WIDTHS, oratio, HERO)
print(f"opt/rule ratio per rung {[round(x, 3) for x in oratio]} -> hero {of:.3f}; x measured rule {HERO_M['sft']['final']:.3f} = {of * HERO_M['sft']['final']:.3f}")
print("\nper-source: ladder forecast (rule arm) vs hero measured after SFT")
for s in sorted(k for k in S[512]["base"] if "/" in k):
    key = "eval_dropless/" + s + "/loss"
    if key not in hero["final"]: continue
    fb, _ = power(WIDTHS, [S[w]["base"][s] for w in WIDTHS], HERO); fr, _ = power(WIDTHS, [S[w]["lr1x"][s] for w in WIDTHS], HERO)
    print(f"  {s.replace('sft/source/', '').replace('nemotron_sft_v3/', '')[:52]:52s} base fc {fb:.3f} meas {hero['base'][key]:.3f} | rule fc {fr:.3f} meas {hero['final'][key]:.3f}")

if OUT:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    BLUE, ORANGE, GREY = "#257de0", "#f47230", "#6b7280"
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=150)
    span = np.geomspace(450, 7000, 50)
    for ax, (title, series) in zip(axes, (
        ("Held-out SFT loss", (("base", "before SFT", GREY, HERO_M["sft"]["base"]), ("rule", "Mochi rule LR (1% of peak)", ORANGE, HERO_M["sft"]["final"]), ("opt", "optimal LR", BLUE, None))),
        ("Held-out replay (pretraining) loss", (("base_replay", "before SFT", GREY, HERO_M["replay"]["base"]), ("rule_replay", "Mochi rule LR (1% of peak)", ORANGE, HERO_M["replay"]["final"]), ("opt_replay", "optimal LR", BLUE, None))))):
        for name, label, color, meas in series:
            k, c = np.polyfit(np.log(WIDTHS), np.log(arms[name]), 1)
            ax.plot(span, np.exp(c + k * np.log(span)), "--", color=color, lw=1.4)
            ax.plot(WIDTHS, arms[name], "o", color=color, ms=7, label=f"{label}: ladder, forecast {F[name]:.3f}")
            ax.plot([HERO], [F[name]], marker="*", ms=15, color=color, mfc="white", mew=1.6, ls="none")
            if meas is not None:
                ax.plot([HERO], [meas], marker="D", ms=8, color=color, ls="none", label=f"   hero measured {meas:.3f}")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(WIDTHS + [HERO]); ax.set_xticklabels([f"d{w}" for w in WIDTHS] + ["hero\nd6144"]); ax.minorticks_off()
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f")); ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
        ax.set_title(title, loc="left", fontweight="bold"); ax.set_xlabel("Model width"); ax.set_ylabel("Loss (nats/token)"); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8.5)
    fig.suptitle("Mix25 ladder → Mochi hero, all on the hero's held-out set  (○ ladder, ☆ forecast, ◆ measured)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(OUT); print("wrote", OUT)
