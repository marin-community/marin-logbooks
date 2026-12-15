"""Plots for the forecast-bias debugging (Snowball and Mochi kept in separate images)."""
import json, math, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "figure.dpi": 150})
di = json.load(open("debug_identity.json")); db = json.load(open("debug_bias.json")); res = di["res"]
GROUPS = [("muonh", "Muon-H banks, 1x", "#2a6fdb"), ("adam", "Adam banks", "#e8743b"), ("muonhlr", "Muon-H banks at 10x-300x", "#19a979"), ("adamlr", "Adam banks at 0.3x-10x", "#945ecf"), ("muonhall", "Muon-H on all weights, 3x-100x", "#d4a72c"), ("other", "Adam on all weights", "#6b7785")]
def grp(i): return "muonh" if (i <= 8 or i == 27) else "adam" if i <= 13 else "adamlr" if i <= 16 else "muonhlr" if i <= 19 else "muonhall" if i <= 23 else "other"
COL = {k: c for k, _, c in GROUPS}
def scatter(ax, f, m, ids, title, lim, xlabel, ylabel):
    f, m = np.array(f), np.array(m)
    ax.plot(lim, lim, ls="--", c="#888", lw=1.2, zorder=1)
    s, i = np.polyfit(f, m, 1)  # measured = i + s * forecast  ->  forecast = (measured - i) / s
    xs = np.array(lim); ax.plot(xs, (xs - i) / s, c="#c33", lw=1, alpha=0.7, zorder=1)
    for g, name, c in GROUPS:
        k = [j for j, r in enumerate(ids) if grp(int(r[1:])) == g]
        if k: ax.scatter(m[k], f[k], s=34, c=c, edgecolor="white", lw=0.6, label=name, zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal"); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10.5, loc="left")
    ax.text(0.03, 0.97, f"mean error {np.mean(f-m):+.3f}\nslope needed {s:.2f}", transform=ax.transAxes, va="top", fontsize=9.5, bbox=dict(fc="white", ec="#ccc", boxstyle="round,pad=0.3"))
ids = list(res)
fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
scatter(axs[0], [res[r]["fc_sft4096"] for r in ids], [res[r]["meas_sft"] for r in ids], ids, "1. As published: all SFT sets, extrapolated to width 4096", (0.42, 1.12), "Snowball measured (loss ratio)", "Ladder forecast, uncalibrated")
scatter(axs[1], [res[r]["fc_sft"] for r in ids], [res[r]["meas_sft"] for r in ids], ids, "2. Snowball's real width (2560)", (0.42, 1.12), "Snowball measured (loss ratio)", "")
scatter(axs[2], [res[r]["fc_macro"] for r in ids], [res[r]["meas_macro"] for r in ids], ids, "3. Width 2560, identity-data set left out", (0.42, 1.12), "Snowball measured (loss ratio, 9 sources)", "")
axs[0].legend(loc="lower right", fontsize=8, frameon=True)
fig.suptitle("Snowball: two fixes remove most of the bias with no calibration (dashed = perfect forecast, red = the line calibration had to apply)", fontsize=11.5, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("figs/snowball_bias_steps.png"); plt.close(fig)

# identity-data: where the loss goes, ladder vs Snowball
rows = [json.loads(l[4:]) for l in open("dump5.jsonl") if l.startswith("ROW")]
base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == "snowflake"}
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]; labels = ["d512\n13 updates", "d768\n38 updates", "d1024\n93 updates", "Snowball d2560\n150 updates"]
b = [base[w]["sft/source/identity-data"]["loss"] for w in (512, 768, 1024)] + [3.8906]
a1 = res["S1"]["ident"] + [res["S1"]["meas_ident"]]; a9 = res["S9"]["ident"] + [float("nan"), res["S9"]["meas_ident"]]
x = np.arange(4); w = 0.26
ax.bar(x - w, b, w, color="#b9c0c9", label="Before SFT")
ax.bar(x, a1, w, color="#2a6fdb", label="After the Muon-H 1x pilot (S1)")
ax.bar(x + w, a9[:2] + [float("nan"), a9[3]], w, color="#e8743b", label="After the Adam-bank pilot (S9)")
for xi, v in zip(list(x - w) + list(x) + list(x + w), b + a1 + a9[:2] + [float("nan"), a9[3]]):
    if v == v: ax.text(xi, v + 0.06, f"{v:.2f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("Loss on the identity-data set (nats per token)"); ax.set_ylim(0, 5.6); ax.legend(fontsize=8.5, loc="upper right")
ax.set_title("The ladder's identity-data loss goes up; Snowball's halves", loc="left", fontsize=10.5)
ax.text(0.01, 0.02, "Training rows drawn from identity-data: ladder 0 of 52-372, Snowball 1-3 of 4,800", transform=ax.transAxes, fontsize=8.5, color="#444")
ax = axs[1]
parts = [("Ladder d1024\nbefore SFT", 0.094 * 3.726, 1.249), ("Snowball\nbefore SFT", 0.094 * 3.8906, 0.9248), ("Snowball\nafter S1", 0.094 * 1.8695, 0.6354), ("Snowball\nafter S9", 0.094 * 1.1933, 0.5016)]
for k, (name, idp, tot) in enumerate(parts):
    ax.bar(k, tot - idp, 0.55, color="#b9c0c9", label="Other 10 SFT sets (90.6% of tokens)" if k == 0 else None)
    ax.bar(k, idp, 0.55, bottom=tot - idp, color="#c0392b", label="identity-data (9.4% of tokens)" if k == 0 else None)
    ax.text(k, tot + 0.02, f"{100*idp/tot:.0f}% of loss", ha="center", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels([p[0] for p in parts]); ax.set_ylabel("Held-out SFT loss (nats per token)"); ax.legend(fontsize=8.5, loc="upper right"); ax.set_ylim(0, 1.5)
ax.set_title("One set is 9% of the tokens and 23-40% of the loss", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig("figs/identity_data.png"); plt.close(fig)

# in-ladder check, Snowflake
def inl(ax, f, m, title, lim):
    f, m = np.array(f), np.array(m); ax.plot(lim, lim, ls="--", c="#888", lw=1.2); s, i = np.polyfit(f, m, 1)
    ax.scatter(m, f, s=34, c="#2a6fdb", edgecolor="white", lw=0.6, zorder=3); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_title(title, loc="left", fontsize=10.5); ax.text(0.03, 0.97, f"mean error {np.mean(f-m):+.3f}\nmean abs. error {np.mean(abs(f-m)):.3f}\nslope needed {s:.2f}", transform=ax.transAxes, va="top", fontsize=9.5, bbox=dict(fc="white", ec="#ccc", boxstyle="round,pad=0.3"))
def pl(ws, ys, t): b_, a_ = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a_ + b_ * math.log(t))
SRC = lambda sets: [k for k in sets if k.startswith("sft/source/") and "identity" not in k and "|" not in k]
macro = lambda sets: float(np.mean([sets[k]["loss"] for k in SRC(sets)]))
meas = json.load(open("measured.json"))
for fam, top, low, name, fn in (("snowflake", 1024, [512, 768], "Snowflake: forecast d1024 from d512 and d768", "inladder_snowflake.png"), ("mochiko", 1536, [512, 768, 1024], "Mochiko: forecast d1536 from d512, d768 and d1024", "inladder_mochiko.png")):
    bs = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == fam}
    rn = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["family"] == fam and r["kind"] == "run" and r["gen"] == "v3": rn[r["recipe"]][(r["width"], r["updates"])].append(r["sets"])
    if fam == "mochiko":
        F = {512: 93, 768: 271, 1024: 725, 1536: 2153}
        def steps(rid): return dict(F) if rid == "m1" else {w: round((25.2 if rid == "m9" else 8.39) / 318.8 * f * 64 / (24 if rid == "m9" else 16)) for w, f in F.items()}
        recs = [f"m{i}" for i in range(1, 10)]
    else:
        def steps(rid): return {512: 43, 768: 125, 1024: 309} if meas[rid.upper()]["updates"] == "500" else {512: 13, 768: 38, 1024: 93}
        recs = [f"s{i}" for i in list(range(1, 9)) + [17, 18, 19, 20, 21, 22, 23, 27]]
    P, M = {"sft": ([], []), "macro": ([], [])}, None
    for rid in recs:
        d = {w: rn[rid][(w, u)] for w, u in steps(rid).items()}
        for key, fnc in (("sft", lambda s: s["sft"]["loss"]), ("macro", macro)):
            rat = {w: float(np.mean([fnc(s) for s in d[w]])) / fnc(bs[w]) for w in d}
            P[key][0].append(pl(low, [rat[w] for w in low], top)); P[key][1].append(rat[top])
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 5.2)); lim = (0.6, 1.12) if fam == "mochiko" else (0.78, 1.12)
    inl(axs[0], *P["sft"], "All SFT sets", lim); inl(axs[1], *P["macro"], "identity-data left out", lim)
    for ax in axs: ax.set_xlabel(f"Measured at d{top} (loss ratio)")
    axs[0].set_ylabel(f"Forecast for d{top} from the rungs below")
    fig.suptitle(name + " (no large run involved)", fontsize=11.5, x=0.01, ha="left"); fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("figs/" + fn); plt.close(fig)

# learning-rate mapping: whole-model Muon-H multiplier
fig, ax = plt.subplots(figsize=(8.2, 5.2))
mult = [1, 3, 10, 30, 100]; rr = ["S1", "S20", "S21", "S22", "S23"]
sb = [res[r]["meas_macro"] for r in rr]; fc = [res[r]["fc_macro"] for r in rr]
ax.plot(mult, sb, "o-", c="#222", lw=1.8, label="Snowball measured")
ax.plot(mult, fc, "s--", c="#2a6fdb", lw=1.5, label="Ladder forecast at the same multiplier")
ax.plot([m / 2.83 for m in mult], fc, "s-", c="#19a979", lw=1.5, label="Ladder forecast, multiplier divided by 2.83 (= sqrt of 8)")
ax.set_xscale("log"); ax.set_xticks([0.3, 1, 3, 10, 30, 100]); ax.set_xticklabels(["0.3", "1", "3", "10", "30", "100"]); ax.set_xlabel("Muon-H learning-rate multiplier at Snowball"); ax.set_ylabel("Loss ratio, identity-data left out")
ax.set_title("The ladder ran about 3x too low a learning rate:\nits 3x point matches Snowball's 1x, its 10x matches 3x, its 30x matches 10x", loc="left", fontsize=10.5); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig("figs/snowball_lr_shift.png"); plt.close(fig)
print("ok")
