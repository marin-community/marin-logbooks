"""Snowball forecast from the corrected-learning-rate Snowflake reruns (v4, one seed), without identity-data, at width 2560, no calibration."""
import json, math, collections, numpy as np
rows = [json.loads(l[4:]) for l in open("dump6.jsonl") if l.startswith("ROW")]
meas = json.load(open("measured.json")); di = json.load(open("debug_identity.json"))
SBm = {r: v["meas_macro"] for r, v in di["res"].items()}; SBs = {r: v["meas_sft"] for r, v in di["res"].items()}
SRC = lambda sets: [k for k in sets if k.startswith("sft/source/") and "identity" not in k and "|" not in k]
macro = lambda sets: float(np.mean([sets[k]["loss"] for k in SRC(sets)]))
ident = lambda sets: sets["sft/source/identity-data"]["loss"]
base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == "snowflake"}
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if r["family"] == "snowflake" and r["kind"] == "run": runs[(r["gen"], r["recipe"])][(r["width"], r["updates"], r["seed"])].append(r["sets"])
def pl(ws, ys, t): b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t))
def ssteps(rid): return {512: 43, 768: 125, 1024: 309} if meas[rid]["updates"] == "500" else {512: 13, 768: 38, 1024: 93}
def table(gen, rid, seeds):
    out = {}
    for w, u in ssteps(rid).items():
        v = [s for sd in seeds for s in runs[(gen, rid.lower())].get((w, u, sd), [])]
        if v: out[w] = dict(macro=float(np.mean([macro(s) for s in v])) / macro(base[w]), sft=float(np.mean([s["sft"]["loss"] for s in v])) / base[w]["sft"]["loss"], ident=float(np.mean([ident(s) for s in v])), n=len(v))
    return out
def stats(tag, f, m, ids=None):
    f, m = np.array(f), np.array(m); s, i = np.polyfit(f, m, 1); rk = lambda x: np.argsort(np.argsort(x))
    print(f"  {tag:62s} n={len(f):2d} bias={np.mean(f-m):+.3f} MAE={np.mean(abs(f-m)):.3f} RMSE={math.sqrt(np.mean((f-m)**2)):.3f} slope={s:.2f} intercept={i:+.3f} rho={np.corrcoef(rk(f), rk(m))[0,1]:.2f}")
    return dict(bias=float(np.mean(f - m)), mae=float(np.mean(abs(f - m))), slope=float(s), intercept=float(i), rho=float(np.corrcoef(rk(f), rk(m))[0, 1]))
ids = list(SBm); T = 2560
t3 = {r: table("v3", r, (0, 1, 2)) for r in ids}; t3s0 = {r: table("v3", r, (0,)) for r in ids}; t4 = {r: table("v4", r, (0,)) for r in ids}
print("v4 rungs per recipe:", collections.Counter(tuple(sorted(t4[r])) for r in ids))
out = {}
print("== non-identity 9-source macro, forecast at 2560, uncalibrated, 25 recipes")
out["v3_all"] = stats("old rate (0.4x planned), 3 seeds, rungs as run", [pl(sorted(t3[r]), [t3[r][w]["macro"] for w in sorted(t3[r])], T) for r in ids], [SBm[r] for r in ids])
out["v4_all"] = stats("corrected rate (x2.83), 1 seed, three rungs", [pl(sorted(t4[r]), [t4[r][w]["macro"] for w in sorted(t4[r])], T) for r in ids], [SBm[r] for r in ids])
out["v4_two"] = stats("corrected rate, d512+d768 only", [pl([512, 768], [t4[r][w]["macro"] for w in (512, 768)], T) for r in ids], [SBm[r] for r in ids])
out["v4_top2"] = stats("corrected rate, d768+d1024 only", [pl([768, 1024], [t4[r][w]["macro"] for w in (768, 1024)], T) for r in ids], [SBm[r] for r in ids])
out["v4_toprung"] = stats("corrected rate, d1024 alone (no extrapolation)", [t4[r][1024]["macro"] for r in ids], [SBm[r] for r in ids])
print("== all SFT sets (pooled), forecast at 2560")
stats("old rate, 3 seeds", [pl(sorted(t3[r]), [t3[r][w]["sft"] for w in sorted(t3[r])], T) for r in ids], [SBs[r] for r in ids])
stats("corrected rate, three rungs", [pl(sorted(t4[r]), [t4[r][w]["sft"] for w in sorted(t4[r])], T) for r in ids], [SBs[r] for r in ids])
print("== in-ladder: d512,d768 -> d1024 (non-identity), corrected rate")
stats("all 25", [pl([512, 768], [t4[r][w]["macro"] for w in (512, 768)], 1024) for r in ids], [t4[r][1024]["macro"] for r in ids])
mh = [r for r in ids if int(r[1:]) in list(range(1, 9)) + [17, 18, 19, 20, 21, 22, 23, 27]]
stats("16 Muon-H (d1024 on H100, no clip)", [pl([512, 768], [t4[r][w]["macro"] for w in (512, 768)], 1024) for r in mh], [t4[r][1024]["macro"] for r in mh])
ad = [r for r in ids if r not in mh]
stats("9 Adam-type (d1024 on GB200, clip)", [pl([512, 768], [t4[r][w]["macro"] for w in (512, 768)], 1024) for r in ad], [t4[r][1024]["macro"] for r in ad])
print("== by family, corrected rate, three rungs")
def grp(i): return "muonh 1x" if (i <= 8 or i == 27) else "adam banks" if i <= 13 else "adam bank LR" if i <= 16 else "muonh bank LR" if i <= 19 else "muonh all LR" if i <= 23 else "other"
res = {}
for r in ids:
    ws = sorted(t4[r]); f4 = pl(ws, [t4[r][w]["macro"] for w in ws], T); f3 = pl(sorted(t3[r]), [t3[r][w]["macro"] for w in sorted(t3[r])], T)
    res[r] = dict(group=grp(int(r[1:])), v4=[t4[r][w]["macro"] for w in ws], v3=[t3[r][w]["macro"] for w in sorted(t3[r])], fc4=f4, fc3=f3, meas=SBm[r], ident4=[t4[r][w]["ident"] for w in ws], sft4=[t4[r][w]["sft"] for w in ws],
                  fc4_sft=pl(ws, [t4[r][w]["sft"] for w in ws], T), meas_sft=SBs[r])
for g in dict.fromkeys(v["group"] for v in res.values()):
    k = [r for r in ids if res[r]["group"] == g]; print(f"  {g:14s} n={len(k)} mean error old {np.mean([res[r]['fc3']-res[r]['meas'] for r in k]):+.3f} -> corrected {np.mean([res[r]['fc4']-res[r]['meas'] for r in k]):+.3f}")
print("\nper recipe: non-identity ratio by rung (corrected rate) -> forecast vs Snowball (error) | old-rate forecast (error) | identity loss by rung")
for r in ids: print("  %-4s %s -> %.3f vs %.3f (%+.3f) | old %.3f (%+.3f) | id %s" % (r, [round(x, 3) for x in res[r]["v4"]], res[r]["fc4"], res[r]["meas"], res[r]["fc4"] - res[r]["meas"], res[r]["fc3"], res[r]["fc3"] - res[r]["meas"], [round(x, 2) for x in res[r]["ident4"]]))
json.dump(dict(res=res, stats=out), open("debug_v4.json", "w"))
