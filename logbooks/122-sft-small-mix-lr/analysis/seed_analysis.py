"""Seed spread for the Mix25 10%-budget, 10%-replay sweep: loss after SFT ÷ before, three data seeds per point,
on the sweep's held-out set and the hero's held-out set, with per-seed power-law forecasts to the hero.

Run from the directory holding herov/, m25scores/ and seedscores/. Usage: seed_analysis.py <outdir>
"""
import csv, collections, json, pathlib, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = [512, 768, 1024, 1536]; H = 6144; MULTS = [1, 8, 10, 12, 16, 32]
COL = {1: "#f47230", 8: "#b8860b", 10: "#8a63d2", 12: "#1aa37a", 16: "#257de0", 32: "#c0392b"}
wts = json.load(open("m25scores/v4_weights.json"))
def sweep(path):
    s = collections.defaultdict(lambda: [0.0, 0.0])
    for r in csv.DictReader(open(path)):
        src, w = wts[r["id"]]; g = "sft" if src.startswith("sft/") else "replay"; k = w if g == "sft" else 1.0
        s[g][0] += k * float(r["nll"]); s[g][1] += k * int(r["tokens"])
    return {g: a / n for g, (a, n) in s.items()}
def hero(path):
    s = collections.defaultdict(lambda: [0.0, 0])
    for r in csv.DictReader(open(path)):
        g = "sft" if r["set"].startswith("sft/") else "replay"; s[g][0] += float(r["nll"]); s[g][1] += int(r["tokens"])
    return {g: a / n for g, (a, n) in s.items()}
def find(names):
    for n in names:
        if pathlib.Path(n).exists(): return n
SETS = {"sweep": (sweep, "t", lambda w: f"m25scores/m25_d{w}_base.csv", "m25scores"), "hero": (hero, "ht", lambda w: f"herov/scores/h_d{w}_base.csv", "herov/scores")}
hb = json.load(open("herov/base.json"))["metrics"]; hm = json.load(open("herov/bundle.json"))["metrics"]
out = pathlib.Path(sys.argv[1]); res = {}
for name, (fn, pre, basef, d0) in SETS.items():
    base = {w: fn(find([basef(w), f"m25scores/d{w}_base.csv"])) for w in W}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
    for ax, g, title in zip(axes, ("sft", "replay"), ("Held-out SFT loss ÷ pre-SFT loss", "Held-out replay loss ÷ pre-SFT loss")):
        for m in MULTS:
            R = []
            for s in (0, 1, 2):
                fs = [f"{d0}/{pre}_d{w}_lr{m}x.csv" if s == 0 else f"seedscores/{pre}_d{w}_lr{m}x_s{s}.csv" for w in W]
                if all(pathlib.Path(f).exists() for f in fs): R.append([fn(f)[g] / base[w][g] for f, w in zip(fs, W)])
            R = np.array(R); f = [float(np.exp(np.polyval(np.polyfit(np.log(W), np.log(r), 1), np.log(H)))) for r in R]
            res[name, g, m] = dict(n=len(R), mean=R.mean(0), sd=R.std(0, ddof=1), fc=np.mean(f), fc_sd=np.std(f, ddof=1), fcs=f)
            print(f"{name:5s} {g:6s} {m:>3}x n={len(R)} mean " + " ".join(f"{x:.3f}" for x in R.mean(0)) + " | sd " + " ".join(f"{x:.3f}" for x in R.std(0, ddof=1)) + f" | hero {np.mean(f):.3f} ± {np.std(f, ddof=1):.3f}")
            if m in (8, 32): continue
            c = COL[m]; mu = R.mean(0); b, a = np.polyfit(np.log(W), np.log(mu), 1); span = np.geomspace(450, 7000, 100)
            ax.plot(span, np.exp(a + b * np.log(span)), "--", color=c, lw=1.2)
            for r in R: ax.plot(W, r, "o", color=c, ms=4.5, alpha=0.45, mew=0)
            ax.errorbar(W, mu, yerr=[mu - R.min(0), R.max(0) - mu], fmt="o", color=c, ms=7, capsize=3, lw=1.2, label=f"{m}×" + (" (Mochi rule, the original LR)" if m == 1 else ""))
            ax.errorbar([H], [np.mean(f)], yerr=[[np.mean(f) - min(f)], [max(f) - np.mean(f)]], fmt="*", color=c, ms=15, mec="white", capsize=3)
            ax.annotate(f"{np.mean(f):.3f}", (H, np.mean(f)), textcoords="offset points", xytext=(10, -4), color=c, fontsize=10)
        if name == "hero":
            meas = hm[f"eval_dropless/{g}/loss"] / hb[f"eval_dropless/{g}/loss"]
            ax.plot([H], [meas], "D", color="#f47230", ms=9, mec="black", mew=1.2, zorder=5); ax.annotate(f"measured {meas:.3f}", (H, meas), textcoords="offset points", xytext=(-12, 9), ha="right", fontsize=10)
        ax.axhline(1, color="#888", lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_xticks(W + [H]); ax.set_xticklabels([f"d{w}" for w in W] + ["hero d6144"]); ax.minorticks_off()
        ax.set_xlim(430, 8800); ax.set_title(title, loc="left", fontweight="bold", fontsize=11); ax.set_xlabel("Model width"); ax.set_ylabel("Loss ratio (1.0 = no change from SFT)"); ax.grid(alpha=0.25)
    axes[0].plot([], [], "*", color="#555", ms=13, ls="", label="hero forecast (mean and range of 3 seeds)")
    if name == "hero": axes[0].plot([], [], "D", color="#f47230", mec="black", ms=8, ls="", label="hero measured, 1,500 updates at 1×")
    axes[0].legend(frameon=False, fontsize=9, title="SFT learning rate, × Mochi rule; bars span 3 data seeds", title_fontsize=9, loc="lower left")
    fig.suptitle(f"Mix25 ladder, 10% SFT budget with 10% replay, 3 seeds: {'hero' if name == 'hero' else 'sweep'}'s held-out set", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(out / f"seeds_ratio_{name}.png", dpi=150)
# paired differences between rates, per seed
for name in SETS:
    for g in ("sft", "replay"):
        for a, b in ((10, 16), (10, 12), (1, 10)):
            ra, rb = res[name, g, a], res[name, g, b]
            print(f"{name} {g} {b}x-{a}x mean diff " + " ".join(f"{x:+.3f}" for x in rb["mean"] - ra["mean"]) + f" | pooled sd " + " ".join(f"{x:.3f}" for x in np.sqrt((ra["sd"]**2 + rb["sd"]**2) / 2)))
