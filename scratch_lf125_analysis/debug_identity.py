"""Redo the Snowball forecast without the identity-data set (9-source macro), at Snowball's true width (2560)."""
import json, math, collections, numpy as np
rows = [json.loads(l[4:]) for l in open("dump5.jsonl") if l.startswith("ROW")]
meas = json.load(open("measured.json"))
SRC = lambda sets: [k for k in sets if k.startswith("sft/source/") and "identity" not in k and "|" not in k]
def macro(sets): ks = SRC(sets); assert len(ks) == 9, ks; return float(np.mean([sets[k]["loss"] for k in ks]))
def ident(sets): return sets["sft/source/identity-data"]["loss"]
def nonid_tok(sets):
    t, ti = sets["sft"]["tokens"], sets["sft/source/identity-data"]["tokens"]
    return (sets["sft"]["loss"] * t - ident(sets) * ti) / (t - ti)
base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == "snowflake"}
runs = collections.defaultdict(lambda: collections.defaultdict(list))
for r in rows:
    if r["family"] == "snowflake" and r["kind"] == "run" and r["gen"] == "v3": runs[r["recipe"]][(r["width"], r["updates"])].append(r["sets"])
# Snowball: 9-source macro without identity-data, from the experiment threads (marin#11783, #11858, #12610, #12677)
SB_BASE = dict(macro=0.6231, ident=3.8906, sft=0.9248)
SB = {"S1": (0.5299 + 0.5281) / 2, "S2": 0.5254, "S3": 0.5271, "S4": 0.5334, "S5": 0.5385, "S6": 0.4895, "S7": 0.4849, "S8": 0.4961, "S9": (0.4554 + 0.4550) / 2, "S10": 0.4484, "S11": 0.4362,
      "S12": (0.4102 + 0.4093) / 2, "S13": 0.3999, "S14": 0.4731, "S15": 0.4575, "S16": 0.5217, "S17": 0.4674, "S18": 0.4362, "S19": 0.4838, "S20": 0.4965, "S21": 0.4617, "S22": 0.4421, "S23": 0.4635, "S24": 0.4632, "S27": 0.5768}
SB_ID = {"S1": (1.8695 + 2.0201) / 2, "S2": 1.8309, "S3": 2.1491, "S4": 2.1344, "S5": 2.3662, "S6": 1.2939, "S7": 1.2696, "S8": 1.7614, "S9": (1.1933 + 1.0498) / 2, "S10": 1.2696, "S11": 2.3100, "S12": (1.0449 + 0.9923) / 2, "S13": 0.8871,
         "S14": 1.3723, "S15": 1.2333, "S16": 1.3970, "S24": 1.0093, "S27": 2.6612}
def pl(ws, ys, t): b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t))
def ssteps(rid): return {512: 43, 768: 125, 1024: 309} if meas[rid]["updates"] == "500" else {512: 13, 768: 38, 1024: 93}
res = {}
for rid in SB:
    st = ssteps(rid); d = {}
    for w, u in st.items():
        v = runs[rid.lower()].get((w, u))
        if v: d[w] = dict(macro=float(np.mean([macro(s) for s in v])) / macro(base[w]), ident=float(np.mean([ident(s) for s in v])), ident_base=ident(base[w]), sft=float(np.mean([s["sft"]["loss"] for s in v])) / base[w]["sft"]["loss"], n=len(v), u=u)
    ws = sorted(d)
    res[rid] = dict(ws=ws, macro=[d[w]["macro"] for w in ws], ident=[d[w]["ident"] for w in ws], sft=[d[w]["sft"] for w in ws], meas_macro=SB[rid] / SB_BASE["macro"], meas_sft=meas[rid]["sft"] / 0.925, meas_ident=SB_ID.get(rid),
                    fc_macro=pl(ws, [d[w]["macro"] for w in ws], 2560), fc_sft=pl(ws, [d[w]["sft"] for w in ws], 2560), fc_sft4096=pl(ws, [d[w]["sft"] for w in ws], 4096))
def stats(tag, f, m):
    f, m = np.array(f), np.array(m); s, i = np.polyfit(f, m, 1); rk = lambda x: np.argsort(np.argsort(x))
    print(f"  {tag:58s} n={len(f):2d} bias={np.mean(f-m):+.3f} MAE={np.mean(abs(f-m)):.3f} slope={s:.2f} intercept={i:+.3f} rho={np.corrcoef(rk(f), rk(m))[0,1]:.2f}")
    return dict(bias=float(np.mean(f - m)), mae=float(np.mean(abs(f - m))), slope=float(s), intercept=float(i))
ids = list(SB); three = [r for r in ids if len(res[r]["ws"]) == 3]
print("identity-data: base loss by width", {w: round(ident(base[w]), 3) for w in sorted(base)}, "Snowball base 3.891; share of held-out SFT tokens %.3f" % (base[1024]["sft/source/identity-data"]["tokens"] / base[1024]["sft"]["tokens"]))
print("non-identity 9-source macro: base by width", {w: round(macro(base[w]), 3) for w in sorted(base)}, "Snowball base 0.623; ladder trend -> 2560: %.3f" % pl([512, 768, 1024], [macro(base[w]) for w in (512, 768, 1024)], 2560))
out = {}
for sel, name in ((ids, "25 recipes with per-set Snowball scores"), (three, "the %d with a d1024 rung" % len(three))):
    print(name)
    out[name] = dict(
        pooled4096=stats("pooled SFT ratio, fit -> 4096 (as published)", [res[r]["fc_sft4096"] for r in sel], [res[r]["meas_sft"] for r in sel]),
        pooled2560=stats("pooled SFT ratio, fit -> 2560", [res[r]["fc_sft"] for r in sel], [res[r]["meas_sft"] for r in sel]),
        macro2560=stats("without identity-data (9-source macro), fit -> 2560", [res[r]["fc_macro"] for r in sel], [res[r]["meas_macro"] for r in sel]),
        macro_top=stats("without identity-data, top rung, no extrapolation", [res[r]["macro"][-1] for r in sel], [res[r]["meas_macro"] for r in sel]))
print("\nper recipe: non-identity macro ratio by rung -> forecast@2560 vs Snowball | identity-data loss by rung vs Snowball")
for r in ids: print("  %-4s" % r, [round(x, 3) for x in res[r]["macro"]], "-> %.3f vs %.3f (%+.3f)" % (res[r]["fc_macro"], res[r]["meas_macro"], res[r]["fc_macro"] - res[r]["meas_macro"]), "| identity", [round(x, 2) for x in res[r]["ident"]], "vs", res[r]["meas_ident"])
json.dump(dict(res=res, stats=out, sb_base=SB_BASE), open("debug_identity.json", "w"))
