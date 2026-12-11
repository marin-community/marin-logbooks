"""Hero forecasts as ratios to the pre-SFT loss, on the hero's held-out set, with the hero's measured ratios."""
import csv, collections, json, pathlib
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = pathlib.Path("herov/scores"); W = np.array([512, 768, 1024, 1536]); H = 6144
MULTS = ["0.25", "0.5", "1", "2", "4", "8", "16", "32", "64"]
def agg(path):
    s = collections.defaultdict(lambda: [0.0, 0])
    for r in csv.DictReader(open(path)):
        g = "sft" if r["set"].startswith("sft/") else "replay"; s[g][0] += float(r["nll"]); s[g][1] += int(r["tokens"])
    return {g: a / n for g, (a, n) in s.items()}
L = {w: {m: agg(p) for m in ["base"] + MULTS if (p := D / f"h_d{w}_{'base' if m == 'base' else 'lr' + m + 'x'}.csv").exists()} for w in W}
hero = {n: json.load(open(f"herov/{n}.json"))["metrics"] for n in ("base", "final")}
hb = {g: hero["base"][f"eval_dropless/{g}/loss"] for g in ("sft", "replay")}; hf = {g: hero["final"][f"eval_dropless/{g}/loss"] for g in ("sft", "replay")}
best = {w: min((m for m in L[w] if m != "base"), key=lambda m: L[w][m]["sft"]) for w in W}
def ext(r):
    b, a = np.polyfit(np.log(W), np.log(r), 1); return float(np.exp(a + b * np.log(H))), b, a
rows = {}
for g in ("sft", "replay"):
    rows[g, "rule / before"] = [L[w]["1"][g] / L[w]["base"][g] for w in W]
    rows[g, "best / before"] = [L[w][best[w]][g] / L[w]["base"][g] for w in W]
    rows[g, "best / rule"] = [L[w][best[w]][g] / L[w]["1"][g] for w in W]
print("best grid LR per rung", best)
for (g, n), r in rows.items():
    f, b, _ = ext(r); m = hf[g] / hb[g] if n == "rule / before" else None
    lvl = f * (hb[g] if "before" in n else hf[g])
    print(f"{g:6s} {n:14s} " + " ".join(f"{x:.3f}" for x in r) + f" | hero forecast {f:.3f} (flat-last {r[-1]:.3f}) | measured {m if m is None else round(m,3)} | implied hero loss {lvl:.3f}")
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharex=True)
C = {"rule / before": "#f47230", "best / before": "#257de0"}
for ax, g, t in zip(axes, ("sft", "replay"), ("Held-out SFT loss after SFT ÷ before SFT", "Held-out replay loss after SFT ÷ before SFT")):
    for n, c in C.items():
        r = rows[g, n]; f, b, a = ext(r); span = np.geomspace(450, 7000, 100)
        ax.plot(span, np.exp(a + b * np.log(span)), "--", color=c, lw=1.3); ax.plot(W, r, "o", color=c, ms=8, label={"rule / before": "Mochi rule LR", "best / before": "best LR"}[n])
        ax.plot([H], [f], "*", color=c, ms=17, mec="white"); ax.annotate(f"{f:.2f}", (H, f), textcoords="offset points", xytext=(8, -4), color=c, fontsize=10)
    m = hf[g] / hb[g]; ax.plot([H], [m], "D", color="#f47230", mec="black", mew=1.4, ms=10); ax.annotate(f"{m:.2f}", (H, m), textcoords="offset points", xytext=(8, 4), fontsize=10, fontweight="bold")
    ax.axhline(1, color="#888", lw=0.8, ls=":"); ax.set_xscale("log"); ax.set_xticks(list(W) + [H]); ax.set_xticklabels([f"d{w}" for w in W] + ["hero d6144"]); ax.minorticks_off()
    ax.set_xlim(430, 8200); ax.set_title(t, loc="left", fontweight="bold", fontsize=11); ax.set_xlabel("Model width"); ax.set_ylabel("Loss ratio (1.0 = no change)"); ax.grid(alpha=0.25)
axes[0].plot([], [], "*", color="#555", ms=14, label="forecast from ladder"); axes[0].plot([], [], "D", color="#f47230", mec="black", ms=9, label="hero measured (rule LR)"); axes[0].legend(frameon=False, fontsize=9)
fig.suptitle("Mix25 ladder → Mochi hero, as ratios to the pre-SFT loss (hero's held-out set)", fontweight="bold", x=0.01, ha="left")
fig.tight_layout(); fig.savefig("herov/ratio_forecast.png", dpi=150)
