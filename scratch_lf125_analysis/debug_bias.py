"""Debug the uncalibrated forecast bias: target width, in-ladder self-consistency, base-loss trend."""
import json, math, collections, numpy as np
rows = [json.loads(l[4:]) for l in open("dump5.jsonl") if l.startswith("ROW")]
meas = json.load(open("measured.json"))
base = {(r["family"], r["width"]): r["sets"]["sft"]["loss"] for r in rows if r["kind"] == "base"}
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if r["kind"] == "run" and r["gen"] == "v3": runs[(r["family"], r["recipe"])][(r["width"], r["updates"])].append(r["sets"]["sft"]["loss"])
def pl(ws, ys, t): b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t)), b
F = {512: 93, 768: 271, 1024: 725, 1536: 2153}
def msteps(rid):
    if rid == "M1": return dict(F)
    share, batch = (25.2 / 318.8, 24) if rid == "M9" else (8.39 / 318.8, 16)
    return {w: round(share * f * 64 / batch) for w, f in F.items()}
def ssteps(rid): return {512: 43, 768: 125, 1024: 309} if meas[rid]["updates"] == "500" else {512: 13, 768: 38, 1024: 93}
def table(fam, rid):
    st = msteps(rid) if fam == "mochiko" else ssteps(rid)
    out = {}
    for w, u in st.items():
        v = runs[(fam, rid.lower())].get((w, u))
        if v: out[w] = (float(np.mean(v)) / base[(fam, w)], float(np.mean(v)), len(v), u)
    return out
print("bases", {k: round(v, 3) for k, v in sorted(base.items())})
# 1. Snowball target width: 4096 (used) vs 2560 (actual hidden width of the 67B model)
print("\n== Snowflake -> Snowball: forecast at 4096 (used) vs 2560 (actual width); ratio and absolute")
ids = [f"S{i}" for i in range(1, 28)]
res = {}
for rid in ids:
    t = table("snowflake", rid); ws = sorted(t); m = meas[rid]["sft"]
    r = [t[w][0] for w in ws]; a = [t[w][1] for w in ws]
    res[rid] = dict(ws=ws, r=r, a=a, meas_ratio=m / 0.925, meas_abs=m,
                    r4096=pl(ws, r, 4096)[0], r2560=pl(ws, r, 2560)[0], slope=pl(ws, r, 2560)[1], a2560=pl(ws, a, 2560)[0], a4096=pl(ws, a, 4096)[0])
    if len(ws) >= 3: res[rid]["r2560_top2"] = pl(ws[1:], r[1:], 2560)[0]
def stats(tag, f, m):
    f, m = np.array(f), np.array(m); s, i = np.polyfit(f, m, 1)
    rk = lambda x: np.argsort(np.argsort(x))
    print(f"  {tag:44s} n={len(f):2d} bias={np.mean(f-m):+.3f} MAE={np.mean(abs(f-m)):.3f} slope(meas~fc)={s:.2f} intercept={i:+.3f} rho={np.corrcoef(rk(f), rk(m))[0,1]:.2f}")
for sel, name in ((ids, "all 27, rungs available"), ([r for r in ids if len(res[r]["ws"]) >= 3], "16 with d1024")):
    print(" ", name)
    stats("ratio fit -> 4096 (as published)", [res[r]["r4096"] for r in sel], [res[r]["meas_ratio"] for r in sel])
    stats("ratio fit -> 2560 (correct width)", [res[r]["r2560"] for r in sel], [res[r]["meas_ratio"] for r in sel])
    stats("absolute fit -> 2560, /0.925", [res[r]["a2560"] / 0.925 for r in sel], [res[r]["meas_ratio"] for r in sel])
    stats("top rung ratio, no extrapolation", [res[r]["r"][-1] for r in sel], [res[r]["meas_ratio"] for r in sel])
print("  base-loss trend: fit d512-d1024 -> 2560: %.3f, -> 4096: %.3f; Snowball measured base 0.925" % (pl([512, 768, 1024], [base[("snowflake", w)] for w in (512, 768, 1024)], 2560)[0], pl([512, 768, 1024], [base[("snowflake", w)] for w in (512, 768, 1024)], 4096)[0]))
# 2. In-ladder self-consistency: fit the lower rungs, predict the top rung
print("\n== In-ladder check: forecast the top rung from the rungs below it (no large run involved)")
f, m = [], []
for rid in [r for r in ids if len(res[r]["ws"]) >= 3]:
    f.append(pl([512, 768], res[rid]["r"][:2], 1024)[0]); m.append(res[rid]["r"][2])
stats("Snowflake: d512,d768 -> d1024 (ratio)", f, m)
mid = [f"M{i}" for i in range(1, 10)]; mres = {}
for rid in mid:
    t = table("mochiko", rid); ws = sorted(t); mres[rid] = dict(ws=ws, r=[t[w][0] for w in ws], a=[t[w][1] for w in ws], u=[t[w][3] for w in ws], meas_ratio=meas[rid]["sft"] / 0.595, meas_abs=meas[rid]["sft"])
    mres[rid]["r6144"] = pl(ws, mres[rid]["r"], 6144)[0]; mres[rid]["a6144"] = pl(ws, mres[rid]["a"], 6144)[0]
stats("Mochiko: d512,d768,d1024 -> d1536 (ratio)", [pl(mres[r]["ws"][:3], mres[r]["r"][:3], 1536)[0] for r in mid], [mres[r]["r"][3] for r in mid])
stats("Mochiko: d512,d768 -> d1024 (ratio)", [pl(mres[r]["ws"][:2], mres[r]["r"][:2], 1024)[0] for r in mid], [mres[r]["r"][2] for r in mid])
stats("Mochiko: d768,d1024 -> d1536 (ratio)", [pl(mres[r]["ws"][1:3], mres[r]["r"][1:3], 1536)[0] for r in mid], [mres[r]["r"][3] for r in mid])
print("\n== Mochiko -> Mochi (target d6144)")
stats("ratio fit -> 6144", [mres[r]["r6144"] for r in mid], [mres[r]["meas_ratio"] for r in mid])
stats("absolute fit -> 6144, /0.595", [mres[r]["a6144"] / 0.595 for r in mid], [mres[r]["meas_ratio"] for r in mid])
print("  base-loss trend: fit d512-d1536 -> 6144: %.3f; fit d768-d1536: %.3f; Mochi measured base 0.595" % (pl([512, 768, 1024, 1536], [base[("mochiko", w)] for w in (512, 768, 1024, 1536)], 6144)[0], pl([768, 1024, 1536], [base[("mochiko", w)] for w in (768, 1024, 1536)], 6144)[0]))
for rid in mid: print("  ", rid, "updates", mres[rid]["u"], "ratio", [round(x, 3) for x in mres[rid]["r"]], "-> fc %.3f meas %.3f" % (mres[rid]["r6144"], mres[rid]["meas_ratio"]), "| abs", [round(x, 3) for x in mres[rid]["a"]], "-> fc %.3f meas %.3f" % (mres[rid]["a6144"], mres[rid]["meas_abs"]))
print()
for rid in ids: print("  ", rid, "ratio", [round(x, 3) for x in res[rid]["r"]], "fc@4096 %.3f fc@2560 %.3f meas %.3f" % (res[rid]["r4096"], res[rid]["r2560"], res[rid]["meas_ratio"]), "| abs fc@2560 %.3f meas %.3f" % (res[rid]["a2560"], res[rid]["meas_abs"]))
json.dump({"snow": res, "mochi": mres}, open("debug_bias.json", "w"))
