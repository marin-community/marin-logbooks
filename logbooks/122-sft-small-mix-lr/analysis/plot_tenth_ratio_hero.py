"""Mix25 10%-budget, 10%-replay ladder on the hero's held-out validation split: loss after SFT ÷ before, per learning
rate, with power-law forecasts to the hero and the measured 1,500-update hero run at the Mochi rule LR.

Run from the directory holding herov/. Usage: plot_tenth_ratio_hero.py <out.png>
"""
import csv, collections, json, pathlib, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = pathlib.Path("herov/scores"); W = np.array([512, 768, 1024, 1536]); H = 6144
ARMS = [(1, "#f47230", "1× (Mochi rule, the original LR)"), (10, "#8a63d2", "10×"), (12, "#1aa37a", "12×"), (16, "#257de0", "16×")]
def agg(path):
    s = collections.defaultdict(lambda: [0.0, 0])
    for r in csv.DictReader(open(path)):
        g = "sft" if r["set"].startswith("sft/") else "replay"; s[g][0] += float(r["nll"]); s[g][1] += int(r["tokens"])
    return {g: a / n for g, (a, n) in s.items()}
base = {w: agg(D / f"h_d{w}_base.csv") for w in W}
hb = json.load(open("herov/base.json"))["metrics"]; hm = json.load(open("herov/bundle.json"))["metrics"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
for ax, g, title in zip(axes, ("sft", "replay"), ("Held-out SFT loss ÷ pre-SFT loss", "Held-out replay loss ÷ pre-SFT loss")):
    meas = hm[f"eval_dropless/{g}/loss"] / hb[f"eval_dropless/{g}/loss"]
    for m, c, name in ARMS:
        r = np.array([agg(D / f"ht_d{w}_lr{m}x.csv")[g] / base[w][g] for w in W])
        b, a = np.polyfit(np.log(W), np.log(r), 1); f = float(np.exp(a + b * np.log(H))); span = np.geomspace(450, 7000, 100)
        ax.plot(span, np.exp(a + b * np.log(span)), "--", color=c, lw=1.3); ax.plot(W, r, "o", color=c, ms=8, label=name)
        ax.plot([H], [f], "*", color=c, ms=17, mec="white"); ax.annotate(f"{f:.3f}", (H, f), textcoords="offset points", xytext=(9, -4), color=c, fontsize=10)
        print(g, m, np.round(r, 3), "hero forecast", round(f, 3), "| measured" if m == 1 else "", round(meas, 3) if m == 1 else "")
    ax.plot([H], [meas], "D", color="#f47230", ms=10, mec="black", mew=1.2, zorder=5)
    ax.annotate(f"measured {meas:.3f}", (H, meas), textcoords="offset points", xytext=(-12, 8 if g == "sft" else 9), ha="right", fontsize=10)
    ax.axhline(1, color="#888", lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_xticks(list(W) + [H]); ax.set_xticklabels([f"d{w}" for w in W] + ["hero d6144"]); ax.minorticks_off()
    ax.set_xlim(430, 8600); ax.set_title(title, loc="left", fontweight="bold", fontsize=11); ax.set_xlabel("Model width"); ax.set_ylabel("Loss ratio (1.0 = no change from SFT)"); ax.grid(alpha=0.25)
axes[0].plot([], [], "*", color="#555", ms=14, label="hero forecast"); axes[0].plot([], [], "D", color="#f47230", mec="black", ms=8, ls="", label="hero measured, 1,500 updates at 1×")
axes[0].legend(frameon=False, fontsize=9, title="SFT learning rate, × Mochi rule", title_fontsize=9, loc="lower left")
fig.suptitle("Mix25 ladder on the hero's held-out set, 10% SFT budget with 10% replay", fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=150)
