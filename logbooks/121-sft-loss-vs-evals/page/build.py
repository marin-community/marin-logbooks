"""Build the SFT-loss vs eval-score dataset (points.csv) and the scatter page (index.html)."""
import csv, json, math
from pathlib import Path

I = "https://github.com/marin-community/marin/issues/"
# family, recipe group, label, updates, x = held-out eval/sft/loss (nats/token), y = Micro210 14-clean % (r1, r2), source
MICRO = [
 ("muonh","Muon-H banks, 20% replay, seed 0",150,0.6354,29.26,24.89,"11858#issuecomment-7061259815"),
 ("muonh","Muon-H banks, 20% replay, seed 2",150,0.6475,24.75,28.77,"11858#issuecomment-7068796776"),
 ("muonh","Muon-H banks, 5% replay",150,0.6275,29.33,22.20,"11783#issuecomment-7062354657"),
 ("muonh","Muon-H banks, 10% replay",150,0.6570,35.23,30.49,"11783#issuecomment-7061850716"),
 ("muonh","Muon-H banks, 40% replay",150,0.6633,23.48,27.22,"11783#issuecomment-7040857506"),
 ("muonh","Muon-H banks, 60% replay",150,0.6903,23.01,25.07,"11783#issuecomment-7040857506"),
 ("muonh","Muon-H banks, BF16-stored weights",150,0.7639,24.46,21.34,"11858#issuecomment-7061259815"),
 ("muonh","Muon-H banks, assistant-only loss mask",150,0.8170,26.69,27.09,"11858#issuecomment-7065619846"),
 ("muonh","Muon-H banks, 20% replay, 8h, first run",500,0.5413,42.68,47.68,"11858#issuecomment-7081822894"),
 ("muonh","Muon-H banks, 20% replay, 8h, repeat run",500,0.5414,44.36,44.16,"11783#issuecomment-7060678471"),
 ("muonh","Muon-H banks, 40% replay, 8h",500,0.5913,44.43,43.58,"11783#issuecomment-7060678471"),
 ("muonh","Muon-H banks, 10% replay, 8h",500,0.5348,50.31,46.84,"11858#issuecomment-7104658330"),
 ("muonh","Muon-H banks at 100x bank LR, seed 2",150,0.4937,52.89,51.52,"12610#issuecomment-7363715912"),
 ("adam","Adam on all weights",150,0.4911,48.08,51.86,"11858#issuecomment-7068771974"),
 ("adam","Adam banks, 20% replay, seed 0",150,0.5016,51.99,51.51,"11858#issuecomment-7068796776"),
 ("adam","Adam banks, 20% replay, seed 2",150,0.4879,46.80,53.57,"11858#issuecomment-7073841642"),
 ("adam","RMSProp-style banks, seed 2",150,0.5362,48.21,50.93,"11858#issuecomment-7074698163"),
 ("adam","Adam banks, 10% replay",150,0.5032,55.57,53.81,"11858#issuecomment-7095004990"),
 ("adam","Adam banks, 0% replay",150,0.5912,52.47,52.16,"11783#issuecomment-7096474728"),
 ("adam","Adam banks, 20% replay, 8h, seed 0",500,0.4488,56.66,58.73,"11858#issuecomment-7081822894"),
 ("adam","Adam banks, later data-mix control, seed 2",150,0.4884,56.08,53.71,"12677#issuecomment-7398191711"),
 ("adam","Adam banks, later mix with eight data cleanups, seed 2",150,0.4982,54.27,54.85,"12677#issuecomment-7398191711"),
 ("adam","Adam banks, 20% replay, 8h, seed 2",500,0.4425,52.01,49.11,"11858#issuecomment-7104658330"),
 ("adam","Adam banks, 10% replay, 8h",500,0.4247,51.02,52.18,"11858#issuecomment-7104658330"),
 ("adam","RMSProp-style banks, 8h",500,0.4433,47.97,53.05,"11858#issuecomment-7087782018"),
 ("nov18","Earlier recipe, 20% replay, seed 0",150,0.5093,48.47,49.28,"11783#issuecomment-7057528630"),
 ("nov18","Earlier recipe, LR 5e-5, clip 1.0",150,0.5022,55.10,51.92,"11858#issuecomment-7064601429"),
 ("nov18","Earlier recipe, LR 5e-5, no clip",150,0.4978,47.11,50.16,"11858#issuecomment-7064601429"),
 ("nov18","Earlier recipe, 10% replay, seed 0",150,0.5429,54.74,51.77,"11783#issuecomment-7057528630"),
 ("nov18","Earlier recipe, 40% replay",150,0.5552,43.72,46.34,"11783#issuecomment-7061331674"),
 ("nov18","Earlier recipe, 10% replay, seed 2",150,0.5005,44.13,49.05,"11783#issuecomment-7064515264"),
 ("nov18","Earlier recipe, 20% replay, seed 2",150,0.5099,47.25,48.11,"11783#issuecomment-7064515264"),
]
# series, label, x = held-out eval/sft/loss, mini chat (710 items), mini agent, mini combined
MINI = [
 ("muonh","Muon-H banks at 1x",0.6475,0.1078,0.0000,0.0978),
 ("muonh","Muon-H banks at 10x",0.5310,0.2008,0.0787,0.1896),
 ("muonh","Muon-H banks at 100x",0.4937,0.1593,0.0299,0.1481),
 ("muonh","Muon-H banks at 300x",0.5404,0.1122,0.0274,0.1043),
 ("adam","Adam banks at 0.3x",0.5341,0.2295,0.0731,0.2149),
 ("adam","Adam banks at 1x",0.4879,0.1819,0.0685,0.1713),
 ("adam","Adam banks at 3x",0.5073,0.1594,0.0457,0.1488),
 ("adam","Adam banks at 10x",0.5780,0.0884,0.0274,0.0827),
]
# label, mix, x = in-training eval/sft/micro_loss at the evaluated step (W&B marin-long-loop), y = Micro210 2026.11.23 mean verifier score
PROD = [
 ("Long-loop run 3, SFT step 388","V5",0.5476,37.33,"sft-2026.11.16.51-5f521fe98946"),
 ("Long-loop run 4, SFT step 359","V7",0.5714,31.96,"sft-2026.11.18.76-6b8636112c90"),
 ("Long-loop run 6, SFT step 565","V9",0.4742,39.79,"sft-2026.11.24.157-a4c19e2cc300"),
]
points = []
for s, label, upd, x, r1, r2, src in MICRO:
    points.append(dict(panel="micro", series=s, label=label, updates=upd, x=x, y=round((r1 + r2) / 2, 2), r1=r1, r2=r2, src=I + src))
for s, label, x, chat, agent, comb in MINI:
    points.append(dict(panel="mini", series=s, label=label, updates=150, x=x, y=round(comb * 100, 2), chat=round(chat * 100, 2), agent=round(agent * 100, 2), src=I + "12610#issuecomment-7418711938"))
# mini pooled over all scored items, two repeats, recomputed from the result stores (reproduces the deltas in #12677)
for label, x, r1, r2 in [("Adam banks, later data-mix control", 0.4884, 18.66, 17.80), ("Adam banks, later mix with eight data cleanups", 0.4982, 21.24, 18.92)]:
    points.append(dict(panel="mini", series="adam", label=label, updates=150, x=x, y=round((r1 + r2) / 2, 2), r1=r1, r2=r2, src=I + "12677"))
for label, mix, x, y, run in PROD:
    points.append(dict(panel="prod", series="prod", label=label, mix=mix, x=x, y=y, src=None))

# Mochi: x = eval_dropless/sft/loss on the same 11 carve-outs (GB200, dropless), scored 9 Dec 2026 (step 400407: 21 Nov)
MOCHI_MICRO = [
 ("m1123","Pretrained base, step 393491",0.5951,24.32),
 ("m1123","Full SFT run, step 400407",0.3013,58.10),
 ("m1123","SFT on the V5 mix, step 2100",0.8452,56.93),
 ("mint","From-base Adam banks, 20% replay, step 1000",0.3424,55.5),
 ("mint","From-base Adam banks, 10% replay, step 1000",0.3344,63.9),
 ("mint","From-base Adam banks, 5% replay, step 1000",0.3357,56.2),
]
MOCHI_MINI = [
 ("mprod","Full SFT run, step 400407",0.3013,40.00),
 ("mfb","From-base Adam banks, 20% replay",0.3424,33.67),
 ("mfb","From-base Muon-H banks, 20% replay",0.3730,29.94),
 ("mfb","From-base Muon-H, 100x bank LR",0.3507,34.04),
 ("mfb","From-base Adam banks + long-context rows",0.3456,32.39),
 ("mfb","From-base Muon-H, 10x bank LR",0.3375,32.80),
 ("mfb","SFT 12-08 mix, Muon-H 10x bank LR, 1500 updates",0.3194,34.40),
]
for s, label, x, y in MOCHI_MICRO:
    points.append(dict(panel="mochi_micro", series=s, label=label, x=x, y=y, src=(I + "11783#issuecomment-7291663724") if s == "mint" else None))
for s, label, x, y in MOCHI_MINI:
    points.append(dict(panel="mochi_mini", series=s, label=label, x=x, y=y, src=(I + ("12772#issuecomment-7485836173" if "long-context" in label else "13158#issuecomment-7602495983" if "12-08" in label else "12610#issuecomment-7604892328")) if s == "mfb" else None))

# Per-benchmark mini-eval scores: item mean per run, averaged over runs (pereval.json, from the eval result stores)
MINI_EVALS = ["arc-agi-2","facts-grounding-v2","frontierscience-olympiad","frontierscience-research","genomeqa","gpqa-diamond","ifbench",
 "imo-answerbench","imo-proofbench","livecodebench-sample","longbench-v2","mrcr","multichallenge","pdbthink","physics-verified",
 "simpleqa-verified","supergpqa-2500","ds-1000","ot-tblite","swebench-multilingual","swebench-pro-hard","swebench-science","tb2"]
AGENT_EVALS = {"ds-1000","ot-tblite","swebench-multilingual","swebench-pro-hard","swebench-science","tb2"}
PE_CK = {
 "sb-muonh1x":("snowball","muonh","Muon-H banks at 1x",0.6475), "sb-muonh10x":("snowball","muonh","Muon-H banks at 10x",0.5310),
 "sb-bank100x":("snowball","muonh","Muon-H banks at 100x",0.4937), "sb-muonh300x":("snowball","muonh","Muon-H banks at 300x",0.5404),
 "sb-wmh10x":("snowball","muonh","Muon-H on all weights at 10x",0.5202),
 "sb-adam0p3x":("snowball","adam","Adam banks at 0.3x",0.5341), "sb-adam1x":("snowball","adam","Adam banks at 1x",0.4879),
 "sb-adam3x":("snowball","adam","Adam banks at 3x",0.5073), "sb-adam10x":("snowball","adam","Adam banks at 10x",0.5780),
 "sb-mixctl":("snowball","adam","Adam banks, later data-mix control",0.4884), "sb-mixclean":("snowball","adam","Adam banks, later mix with eight data cleanups",0.4982),
 "mo-r20":("mochi","adam","From-base Adam banks, 20% replay",0.3424), "mo-muonh":("mochi","muonh","From-base Muon-H banks, 20% replay",0.3730),
 "mo-bank100x":("mochi","muonh","From-base Muon-H, 100x bank LR",0.3507), "mo-684v4e":("mochi","adam","From-base Adam banks + long-context rows",0.3456),
}
PE = json.loads(Path("pereval.json").read_text())
pe_points = []
for k, (model, series, label, x) in PE_CK.items():
    for ev, v in PE.get(k, {}).items():
        if ev in MINI_EVALS:
            pe_points.append(dict(model=model, series=series, label=label, x=x, suite="mini-agent" if ev in AGENT_EVALS else "mini-chat", eval=ev, y=round(v["score"] * 100, 2), runs=v["runs"], items=v["items"]))
MICRO_SOURCES = ["AIME24","OlympiadBench","MATH-500","GSM8K","NUPA","GPQA","MMLU-Pro","TriviaQA","TruthfulQA","IFBench","HumanEval+","MBPP+","CruxEval","MRCR"]
# Per-source Micro210 scores (avg_score from each run's aggregated_results.jsonl; mean of the two runs for Snowball)
pe_points += json.loads(Path("micro210_persource.json").read_text())
# Fully trained Snowball checkpoints with full-eval-policy results. Loss scored through vLLM prompt logprobs on the same
# 11 SFT sets (fullpol_loss.json); calibrated against two trainer-scored checkpoints (0.4888 vs 0.4884, 0.6172 vs 0.6165).
FULL_CK = {"sft0921": "SFT 09.21", "sft1005": "SFT 10.05", "dare": "DARE linear merge (10.12)", "v011": "Snowball v0.1.1",
           "v01": "Snowball v0.1", "f000": "SFT-continue control", "inv20": "RL policy, step 20"}
# Only these two are SFT checkpoints. The other five went through RL, merging or release after SFT and are context only.
FULL_SFT = {"sft0921", "sft1005"}
FULL_POL = {"eval-policy-2026-10-23-verified": "full-1023", "marin-2026-11-30": "full-1130"}
FULL_LOSS = json.loads(Path("fullpol_loss.json").read_text())
FULL = json.loads(Path("fullpol.json").read_text())
full_groups = {v: [] for v in FULL_POL.values()}
for key, evs in FULL.items():
    ck, pol = key.split("|")
    for ev, v in evs.items():
        pe_points.append(dict(model="snowball", series="full" if ck in FULL_SFT else "post", label=FULL_CK[ck], x=FULL_LOSS[ck], suite=FULL_POL[pol], eval=ev, y=round(v["score"], 2), runs=v["runs"], items=v["items"]))
        if ev not in full_groups[FULL_POL[pol]]: full_groups[FULL_POL[pol]].append(ev)
# Replay loss: token-weighted loss on the 4 pretraining replay sets scored alongside the SFT sets (eval/replay/loss),
# keyed by the checkpoint's held-out SFT loss (replay.json: score files and issue tables). Snowball only for now.
REPLAY = {k: v["replay"] for k, v in json.loads(Path("replay.json").read_text()).items()}
REPLAY_MOCHI = json.loads(Path("replay_mochi.json").read_text())  # same pass, dropless scorer
for p_ in points + pe_points:
    kind = p_["panel" if "panel" in p_ else "model"]
    if kind in ("micro", "mini", "snowball"):
        p_["xr"] = REPLAY.get(f'{p_["x"]:.4f}')
    elif kind.startswith("mochi"):
        p_["xr"] = REPLAY_MOCHI.get(f'{p_["x"]:.4f}')
PE_GROUPS = [["micro210", MICRO_SOURCES], ["mini-chat", [e for e in MINI_EVALS if e not in AGENT_EVALS]], ["mini-agent", [e for e in MINI_EVALS if e in AGENT_EVALS]], ["full-1023", sorted(full_groups["full-1023"])], ["full-1130", sorted(full_groups["full-1130"])]]
with open("pereval_points.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model","series","label","x","xr","suite","eval","y","runs","items"]); w.writeheader(); w.writerows(pe_points)

def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
    for k, i in enumerate(o): r[i] = k
    return r
def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b))
stats = {}
for panel in ("micro", "mini"):
    ps = [p for p in points if p["panel"] == panel]
    xs, ys = [p["x"] for p in ps], [p["y"] for p in ps]
    stats[panel] = dict(n=len(ps), pearson=round(pearson(xs, ys), 2), spearman=round(pearson(rank(xs), rank(ys)), 2))
sub = [p for p in points if p["panel"] == "micro" and p["x"] < 0.6]
stats["micro_below_0.6"] = dict(n=len(sub), pearson=round(pearson([p["x"] for p in sub], [p["y"] for p in sub]), 2), spearman=round(pearson(rank([p["x"] for p in sub]), rank([p["y"] for p in sub])), 2))
for panel in ("micro", "mini"):
    ps = [p for p in points if p["panel"] == panel and p.get("xr") is not None]
    xs, ys = [p["xr"] for p in ps], [p["y"] for p in ps]
    stats[panel + "_replay"] = dict(n=len(ps), pearson=round(pearson(xs, ys), 2), spearman=round(pearson(rank(xs), rank(ys)), 2))
print(stats)

cols = ["panel", "series", "label", "updates", "mix", "x", "xr", "y", "r1", "r2", "chat", "agent", "src"]
with open("points.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(points)
import predictors
PRED = predictors.build(points, pe_points)
Path("predictors.json").write_text(json.dumps(PRED, indent=1))
html = Path("template.html").read_text().replace("/*DATA*/", json.dumps(points)).replace("/*STATS*/", json.dumps(stats)).replace("/*PEDATA*/", json.dumps(pe_points)).replace("/*PEORDER*/", json.dumps(PE_GROUPS)).replace("/*PRED*/", json.dumps(PRED))
Path("index.html").write_text(html)
