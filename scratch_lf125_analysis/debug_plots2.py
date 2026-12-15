import json, math, collections, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "figure.dpi": 150})
rows = [json.loads(l[4:]) for l in open("dump5.jsonl") if l.startswith("ROW")]
mv = json.load(open("mochi_sftval.json")); di = json.load(open("debug_identity.json")); res = di["res"]
def pl(ws, ys, t): b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t))
# --- identity-data figure (Snowball / Snowflake)
base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == "snowflake"}
fig, axs = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]; labels = ["Ladder d512\n13 updates, 52 rows", "Ladder d768\n38 updates, 152 rows", "Ladder d1024\n93 updates, 372 rows", "Snowball d2560\n150 updates, 4,800 rows"]
b = [base[w]["sft/source/identity-data"]["loss"] for w in (512, 768, 1024)] + [3.8906]
a1 = res["S1"]["ident"] + [res["S1"]["meas_ident"]]; a9 = res["S9"]["ident"] + [float("nan"), res["S9"]["meas_ident"]]
x = np.arange(4); w = 0.26
ax.bar(x - w, b, w, color="#b9c0c9", label="Before SFT"); ax.bar(x, a1, w, color="#2a6fdb", label="After the Muon-H 1x pilot (S1)"); ax.bar(x + w, a9, w, color="#e8743b", label="After the Adam-bank pilot (S9)")
for xi, v in zip(list(x - w) + list(x) + list(x + w), b + a1 + a9):
    if v == v: ax.text(xi, v + 0.06, f"{v:.2f}", ha="center", fontsize=8.5)
ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9); ax.set_ylabel("Loss on the identity-data set (nats per token)"); ax.set_ylim(0, 5.9); ax.legend(fontsize=8.5, loc="upper right")
ax.set_title("identity-data: the ladder's loss goes up, Snowball's halves", loc="left", fontsize=10.5)
ax.set_xlabel("identity-data rows drawn in training: 0 on every ladder rung; 1 to 3 at Snowball", fontsize=9, color="#333")
ax = axs[1]
parts = [("Ladder d1024\nbefore SFT", 0.094 * 3.726, 1.249), ("Snowball\nbefore SFT", 0.094 * 3.8906, 0.9248), ("Snowball\nafter S1", 0.094 * 1.8695, 0.6354), ("Snowball\nafter S9", 0.094 * 1.1933, 0.5016)]
for k, (name, idp, tot) in enumerate(parts):
    ax.bar(k, tot - idp, 0.55, color="#b9c0c9", label="Other 10 SFT sets (90.6% of tokens)" if k == 0 else None)
    ax.bar(k, idp, 0.55, bottom=tot - idp, color="#c0392b", label="identity-data (9.4% of tokens)" if k == 0 else None)
    ax.text(k, tot + 0.02, f"{100*idp/tot:.0f}% of loss", ha="center", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels([p[0] for p in parts], fontsize=9); ax.set_ylabel("Held-out SFT loss (nats per token)"); ax.legend(fontsize=8.5, loc="upper right"); ax.set_ylim(0, 1.5)
ax.set_title("One set is 9% of the tokens and 22-40% of the loss", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig("figs/identity_data.png"); plt.close(fig)
# --- Mochi figure
base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == "mochiko"}
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if r["family"] == "mochiko" and r["kind"] == "run" and r["gen"] == "v3": runs[r["recipe"]][(r["width"], r["updates"])].append(r["sets"])
mb = mv["sftval-mochi-base-step393491"]["metrics"]; m2 = mv["sftval-mochi-fresh-adam-r20-step1000-r2"]["metrics"]
ws = sorted(base); st = {512: 10, 768: 29, 1024: 76, 1536: 227}
NAMES = {"sft/pooled": "pooled", "sft/source/agenttrove": "agenttrove", "sft/source/identity-data": "identity-data", "sft/source/nemotron_sft_v3/agentic_v2/interactive_agent": "interactive agent", "sft/source/nemotron_sft_v3/competitive_programming_v2/competitive_coding_python": "competitive coding",
         "sft/source/nemotron_sft_v3/finance_v1/train": "finance", "sft/source/nemotron_sft_v3/math_proofs_v1/lean": "Lean proofs", "sft/source/nemotron_sft_v3/math_v3/train": "math", "sft/source/nemotron_sft_v3/multilingual_v1/code_zh": "code (zh)", "sft/source/nemotron_sft_v3/multilingual_v1/stem_ja": "STEM (ja)", "sft/source/nemotron_sft_v3/science_v2/vendor": "science"}
rec = []
for k, nm in NAMES.items():
    wk = "eval_dropless/" + k + "/loss"; bl = [base[w][k]["loss"] for w in ws]
    rl = [float(np.mean([x[k]["loss"] for x in runs["m2"][(w, st[w])]])) for w in ws]
    rec.append(dict(name=nm, base_gap=100 * (mb[wk] / pl(ws, bl, 6144) - 1), fc=pl(ws, [a / b_ for a, b_ in zip(rl, bl)], 6144), meas=m2[wk] / mb[wk]))
fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2))
ax = axs[0]; o = sorted(rec, key=lambda r: r["meas"] - r["fc"]); y = np.arange(len(o))
for yi, r in zip(y, o): ax.plot([r["meas"], r["fc"]], [yi, yi], c="#b9c0c9", lw=2, zorder=1)
ax.scatter([r["fc"] for r in o], y, c="#2a6fdb", s=46, zorder=3, label="Ladder forecast (uncalibrated)"); ax.scatter([r["meas"] for r in o], y, c="#222", s=46, marker="D", zorder=3, label="Mochi measured")
ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in o]); ax.set_xlabel("Loss after the Adam-bank pilot (M2) / loss before SFT, per held-out set"); ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.42)); ax.set_xlim(0.15, 1.0)
ax.set_title("Mochi: finance and interactive-agent collapse at Mochi, not on the ladder", loc="left", fontsize=10.5)
ax = axs[1]; o = sorted(rec, key=lambda r: r["base_gap"]); y = np.arange(len(o))
ax.barh(y, [r["base_gap"] for r in o], color=["#c0392b" if r["name"] == "identity-data" else "#8a94a3" for r in o])
for yi, r in zip(y, o): ax.text(r["base_gap"] + (1 if r["base_gap"] >= 0 else -1), yi, f"{r['base_gap']:+.0f}%", va="center", ha="left" if r["base_gap"] >= 0 else "right", fontsize=9)
ax.set_yticks(y); ax.set_yticklabels([r["name"] for r in o]); ax.axvline(0, c="#444", lw=1); ax.set_xlabel("Mochi's loss before SFT, relative to the ladder's trend at width 6144"); ax.set_xlim(-12, 58)
ax.set_title("Mochi's starting checkpoint is not on the ladder's trend", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig("figs/mochi_per_set.png"); plt.close(fig)
print(json.dumps(rec, indent=0)[:1500])
