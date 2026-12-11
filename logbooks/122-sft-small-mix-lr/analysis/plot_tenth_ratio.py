"""Mix25 10%-budget, 10%-replay sweep as ratios to the pre-SFT loss, with power-law forecasts to the hero.

Usage: plot_tenth_ratio.py <summaries.jsonl> <out.png>. 10x and 12x are interpolated (quadratic in log2 LR through
4x-32x) until measured rows t_d<W>_lr10x / lr12x exist in the summaries.
"""
import json, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("val", "v1") == "v1": R[r["label"]] = r
W = np.array([512, 768, 1024, 1536]); H = 6144
ARMS = [(1, "#f47230", "1× (Mochi rule, the original LR)"), (10, "#8a63d2", "10×"), (12, "#1aa37a", "12×"), (16, "#257de0", "16×")]
def loss(w, m, key):
    lab = f"t_d{w}_lr{m}x"
    if lab in R: return R[lab][key], True
    xs = np.log2([4, 8, 16, 32]); ys = [R[f"t_d{w}_lr{k}x"][key] for k in (4, 8, 16, 32)]
    return float(np.polyval(np.polyfit(xs, ys, 2), np.log2(m))), False
fig, axes = plt.subplots(1, 2, figsize=(13, 5.3))
for ax, key, title in zip(axes, ("sft_mix", "replay"), ("Held-out SFT loss ÷ pre-SFT loss", "Held-out replay loss ÷ pre-SFT loss")):
    for m, c, name in ARMS:
        vals = [loss(w, m, key) for w in W]; base = np.array([R[f"d{w}_base"][key] for w in W])
        r = np.array([v for v, _ in vals]) / base; meas = all(ok for _, ok in vals)
        b, a = np.polyfit(np.log(W), np.log(r), 1); f = float(np.exp(a + b * np.log(H))); span = np.geomspace(450, 7000, 100)
        ax.plot(span, np.exp(a + b * np.log(span)), "--", color=c, lw=1.3)
        ax.plot(W, r, "o", color=c, ms=8, mfc=c if meas else "white", mew=1.8, label=name + ("" if meas else " (interpolated)"))
        ax.plot([H], [f], "*", color=c, ms=17, mec="white")
        ax.annotate(f"{f:.3f}", (H, f), textcoords="offset points", xytext=(9, -4), color=c, fontsize=10)
        print(key, m, "measured" if meas else "interp", np.round(r, 3), "hero", round(f, 3))
    ax.axhline(1, color="#888", lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_xticks(list(W) + [H]); ax.set_xticklabels([f"d{w}" for w in W] + ["hero d6144"]); ax.minorticks_off()
    ax.set_xlim(430, 8600); ax.set_title(title, loc="left", fontweight="bold", fontsize=11); ax.set_xlabel("Model width"); ax.set_ylabel("Loss ratio (1.0 = no change from SFT)"); ax.grid(alpha=0.25)
axes[0].plot([], [], "*", color="#555", ms=14, label="hero forecast"); axes[0].legend(frameon=False, fontsize=9, title="SFT learning rate, × Mochi rule", title_fontsize=9, loc="lower left")
fig.suptitle("Mix25 ladder, 10% SFT budget with 10% replay: loss after SFT as a ratio to before", fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=150)
