"""Checks raised in review of the #125 report: single-rung baselines, within-budget metrics, stricter CV, seed aggregation."""
import json, math, itertools, collections, random
import numpy as np
rows = [json.loads(l[4:]) for l in open("dump3.jsonl") if l.startswith("ROW")]
meas = json.load(open("measured.json"))
base = {(r["family"], r["width"]): r["sets"]["sft"]["loss"] for r in rows if r["kind"] == "base"}
runs = collections.defaultdict(dict)
for r in rows:
    if r["kind"] == "run" and r["gen"] == "v3": runs[(r["family"], r["recipe"], r["updates"], r["seed"])][r["width"]] = r["sets"]["sft"]["loss"]
F = {512: 93, 768: 271, 1024: 725, 1536: 2153}
def msteps(rid):
    if rid == "M1": return dict(F)
    share, batch = (25.2 / 318.8, 24) if rid == "M9" else (8.39 / 318.8, 16)
    return {w: round(share * f * 64 / batch) for w, f in F.items()}
def ssteps(rid): return {512: 43, 768: 125} if meas[rid]["updates"] == "500" else {512: 13, 768: 38}
def ratios(fam, rid):
    steps = msteps(rid) if fam == "mochiko" else ssteps(rid)
    out = {w: [] for w in steps}
    for (f, rec, u, seed), by_w in sorted(runs.items()):
        if f == fam and rec == rid.lower():
            for w, loss in by_w.items():
                if steps.get(w) == u: out[w].append(loss / base[(fam, w)])
    return out  # width -> [ratio per seed, in seed order]
def pl(ws, ys, target):
    b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(target))
HERO = {"mochiko": (6144, 0.595), "snowflake": (4096, 0.925)}
def forecasts(fam, rid):
    R = ratios(fam, rid); ws = sorted(R); T = HERO[fam][0]; n = min(len(R[w]) for w in ws)
    per_seed = [pl(ws, [R[w][i] for w in ws], T) for i in range(n)]
    out = {"per_seed": float(np.mean(per_seed)), "per_seed_sd": float(np.std(per_seed, ddof=1)),
           "rung_means": pl(ws, [np.mean(R[w]) for w in ws], T),
           "pooled": pl([w for w in ws for _ in R[w]], [v for w in ws for v in R[w]], T),
           "top_rung": float(np.mean(R[ws[-1]])), "top_rung_sd": float(np.std(R[ws[-1]], ddof=1))}
    combos = list(itertools.product(*[range(len(R[w])) for w in ws]))
    allp = [pl(ws, [R[w][c[k]] for k, w in enumerate(ws)], T) for c in combos]
    out["all_pairings"] = float(np.mean(allp)); out["pairing_sd"] = float(np.std(allp))
    if fam == "mochiko":
        out["drop_d512"] = pl(ws[1:], [np.mean(R[w]) for w in ws[1:]], T)
        out["top_two"] = pl(ws[2:], [np.mean(R[w]) for w in ws[2:]], T)
    return out
def spearman(a, b): return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
def pairs(a, b):
    p = list(itertools.combinations(range(len(a)), 2)); return sum((a[i] - a[j]) * (b[i] - b[j]) > 0 for i, j in p) / len(p)
def loro(f, m):
    return np.array([np.polyval(np.polyfit(np.delete(f, i), np.delete(m, i), 1), f[i]) for i in range(len(f))])
def null(m): return np.array([np.mean(np.delete(m, i)) for i in range(len(m))])
def report(tag, f, m):
    if len(f) < 4: print(f"  {tag:34s} n={len(f)} too few for LORO"); return
    c = loro(f, m); nl = null(m)
    print(f"  {tag:34s} n={len(f):2d} rho={spearman(f, m):5.2f} pairs={pairs(f, m):4.2f} rawMAE={np.mean(abs(f-m)):.3f} calMAE={np.mean(abs(c-m)):.3f} calRMSE={math.sqrt(np.mean((c-m)**2)):.3f} nullMAE={np.mean(abs(nl-m)):.3f}")
res = {}
for fam, ids in (("mochiko", [f"M{i}" for i in range(1, 10)]), ("snowflake", [f"S{i}" for i in range(1, 28)])):
    fc = {r: forecasts(fam, r) for r in ids}; m = np.array([meas[r]["sft"] / HERO[fam][1] for r in ids]); res[fam] = (ids, fc, m)
    print(f"\n=== {fam}: forecast variants, all recipes")
    for v in [k for k in fc[ids[0]] if not k.endswith("_sd")]:
        report(v, np.array([fc[r][v] for r in ids]), m)
    print("  seed sd of per-seed forecast: median %.3f max %.3f | pairing sd median %.3f max %.3f | mean(all pairings) - paired: %.4f" % (
        np.median([fc[r]["per_seed_sd"] for r in ids]), max(fc[r]["per_seed_sd"] for r in ids), np.median([fc[r]["pairing_sd"] for r in ids]), max(fc[r]["pairing_sd"] for r in ids),
        np.mean([fc[r]["all_pairings"] - fc[r]["per_seed"] for r in ids])))
# ---- subsets
ids, fc, m = res["mochiko"]; idx = {r: i for i, r in enumerate(ids)}
def sub(sel, variants, fam="mochiko"):
    ids, fc, m = res[fam]; ii = [i for i, r in enumerate(ids) if r in sel]
    for v in variants: report(v, np.array([fc[ids[i]][v] for i in ii]), m[ii])
print("\n=== mochiko within 2.6% budget, fresh start (M2-M8)"); sub({f"M{i}" for i in range(2, 9)}, ["per_seed", "rung_means", "top_rung", "drop_d512", "top_two"])
print("=== mochiko competitive five (M2,M3,M4,M6,M8)"); sub({"M2", "M3", "M4", "M6", "M8"}, ["per_seed", "top_rung", "drop_d512"])
S = res["snowflake"]; sid = S[0]
long = {r for r in sid if meas[r]["updates"] == "500"}; muonh1 = {f"S{i}" for i in list(range(1, 9)) + [27]}
print("\n=== snowflake 150-update only"); sub(set(sid) - long, ["per_seed", "rung_means", "top_rung"], "snowflake")
print("=== snowflake 500-update only"); sub(long, ["per_seed", "top_rung"], "snowflake")
print("=== snowflake without Muon-H 1x"); sub(set(sid) - muonh1, ["per_seed", "top_rung"], "snowflake")
comp = {r for r, mm in zip(sid, S[2]) if mm < 0.60}
print("=== snowflake competitive band (measured < 0.60), n=%d" % len(comp)); sub(comp, ["per_seed", "top_rung"], "snowflake")
# ---- stricter CV on snowflake
def fam_of(i): return "muonh" if (i <= 8 or i == 27) else "adam" if i <= 13 else "adamlr" if i <= 16 else "muonhlr" if i <= 19 else "muonhall" if i <= 23 else "other"
for v in ("per_seed", "top_rung"):
    f = np.array([S[1][r][v] for r in sid]); m = S[2]; fams = [fam_of(int(r[1:])) for r in sid]
    pred = np.zeros(len(f))
    for g in set(fams):
        tr = [i for i, x in enumerate(fams) if x != g]; te = [i for i, x in enumerate(fams) if x == g]
        pred[te] = np.polyval(np.polyfit(f[tr], m[tr], 1), f[te])
    print(f"\n=== snowflake leave-one-family-out, {v}: MAE {np.mean(abs(pred-m)):.3f} RMSE {math.sqrt(np.mean((pred-m)**2)):.3f}; by family " + ", ".join(f"{g} {np.mean(abs(pred-m)[[i for i,x in enumerate(fams) if x==g]]):.3f}" for g in sorted(set(fams))))
    for k in (3, 5, 10, 15):
        p = np.polyval(np.polyfit(f[:k], m[:k], 1), f[k:]); nl = np.mean(m[:k])
        print(f"  forward split by recipe number, first {k:2d} anchors -> rest: MAE {np.mean(abs(p-m[k:])):.3f} (mean-of-anchors baseline {np.mean(abs(nl-m[k:])):.3f})")
    random.seed(0)
    for k in (2, 3, 5, 10):
        errs, nulls = [], []
        for _ in range(2000):
            tr = random.sample(range(len(f)), k); te = [i for i in range(len(f)) if i not in tr]
            if np.ptp(f[tr]) < 1e-6: continue
            p = np.polyval(np.polyfit(f[tr], m[tr], 1), f[te]); errs.append(np.mean(abs(p - m[te]))); nulls.append(np.mean(abs(np.mean(m[tr]) - m[te])))
        print(f"  random {k:2d} anchors: median MAE {np.median(errs):.3f}, 90th pct {np.percentile(errs, 90):.3f} (mean-of-anchors baseline median {np.median(nulls):.3f})")
# mochi regime CV and anchors
f = np.array([fc[r]["per_seed"] for r in ids]); mm = res["mochiko"][2]
fresh = [i for i, r in enumerate(ids) if r not in ("M1", "M9")]; rest = [i for i, r in enumerate(ids) if r in ("M1", "M9")]
p = np.polyval(np.polyfit(f[fresh], mm[fresh], 1), f[rest]); print("\n=== mochiko: line fitted on fresh-start recipes, applied to restored (M1, M9): preds", np.round(p, 3), "measured", np.round(mm[rest], 3))
random.seed(0)
for k in (2, 3, 5):
    errs = []
    for _ in range(2000):
        tr = random.sample(range(9), k); te = [i for i in range(9) if i not in tr]
        pp = np.polyval(np.polyfit(f[tr], mm[tr], 1), f[te]); errs.append(np.mean(abs(pp - mm[te])))
    print(f"  mochiko random {k} anchors: median MAE {np.median(errs):.3f}, 90th pct {np.percentile(errs, 90):.3f}")
# ---- top-k selection on snowflake
f = np.array([S[1][r]["per_seed"] for r in sid]); m = S[2]; order = np.argsort(f); best = m.min()
print("\n=== snowflake selection: forecast top-5", [(sid[i], round(float(m[i]), 3), int(np.argsort(np.argsort(m))[i]) + 1) for i in order[:5]], "| true top-3", [sid[i] for i in np.argsort(m)[:3]])
print("  top-1 regret %.3f; best-of-top-3 regret %.3f; best-of-top-5 regret %.3f" % (m[order[0]] - best, m[order[:3]].min() - best, m[order[:5]].min() - best))
for nm, sel in (("150-update", [i for i, r in enumerate(sid) if r not in long]), ("500-update", [i for i, r in enumerate(sid) if r in long])):
    o = sorted(sel, key=lambda i: f[i]); b = min(m[i] for i in sel)
    print(f"  within {nm}: forecast top-3 {[sid[i] for i in o[:3]]} true top-3 {[sid[i] for i in sorted(sel, key=lambda i: m[i])[:3]]} top-1 regret {m[o[0]]-b:.3f} best-of-top-3 regret {min(m[i] for i in o[:3])-b:.3f}")
json.dump({fam: {r: res[fam][1][r] for r in res[fam][0]} for fam in res}, open("review_forecasts.json", "w"))
