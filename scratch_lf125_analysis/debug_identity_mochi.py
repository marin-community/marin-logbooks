"""Mochi: forecast with and without identity-data, using Mochi's per-set scores from the sftval W&B runs. Also in-ladder top-rung checks without identity-data."""
import json, math, collections, numpy as np
rows = [json.loads(l[4:]) for l in open("dump5.jsonl") if l.startswith("ROW")]
mv = json.load(open("mochi_sftval.json"))
def pl(ws, ys, t): b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t))
def stats(tag, f, m):
    f, m = np.array(f), np.array(m); s, i = np.polyfit(f, m, 1); rk = lambda x: np.argsort(np.argsort(x))
    print(f"  {tag:60s} n={len(f):2d} bias={np.mean(f-m):+.3f} MAE={np.mean(abs(f-m)):.3f} slope={s:.2f} intercept={i:+.3f} rho={np.corrcoef(rk(f), rk(m))[0,1]:.2f}")
SRC = lambda sets: [k for k in sets if k.startswith("sft/source/") and "identity" not in k and "|" not in k]
def macro(sets): ks = SRC(sets); assert len(ks) == 9, ks; return float(np.mean([sets[k]["loss"] for k in ks]))
def ident(sets): return sets["sft/source/identity-data"]["loss"]
for fam in ("mochiko", "snowflake"):
    base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == fam}
    runs = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["family"] == fam and r["kind"] == "run" and r["gen"] == "v3": runs[r["recipe"]][(r["width"], r["updates"])].append(r["sets"])
    if fam == "mochiko":
        F = {512: 93, 768: 271, 1024: 725, 1536: 2153}
        def steps(rid):
            if rid == "m1": return dict(F)
            share, batch = (25.2 / 318.8, 24) if rid == "m9" else (8.39 / 318.8, 16)
            return {w: round(share * f * 64 / batch) for w, f in F.items()}
        recs = [f"m{i}" for i in range(1, 10)]
    else:
        meas = json.load(open("measured.json"))
        def steps(rid): return {512: 43, 768: 125, 1024: 309} if meas[rid.upper()]["updates"] == "500" else {512: 13, 768: 38, 1024: 93}
        recs = [f"s{i}" for i in list(range(1, 9)) + [17, 18, 19, 20, 21, 22, 23, 27]]
    T = {}
    for rid in recs:
        d = {}
        for w, u in steps(rid).items():
            v = runs[rid].get((w, u))
            if v: d[w] = dict(macro=float(np.mean([macro(s) for s in v])) / macro(base[w]), sft=float(np.mean([s["sft"]["loss"] for s in v])) / base[w]["sft"]["loss"], ident=float(np.mean([ident(s) for s in v])))
        T[rid] = d
    print(f"== {fam}: identity-data base loss", {w: round(ident(base[w]), 2) for w in sorted(base)}, "| non-identity macro base", {w: round(macro(base[w]), 3) for w in sorted(base)})
    top = max(base); low = [w for w in sorted(base) if w < top]
    stats(f"in-ladder: {low} -> d{top}, pooled SFT ratio", [pl(low, [T[r][w]["sft"] for w in low], top) for r in recs], [T[r][top]["sft"] for r in recs])
    stats(f"in-ladder: {low} -> d{top}, without identity-data", [pl(low, [T[r][w]["macro"] for w in low], top) for r in recs], [T[r][top]["macro"] for r in recs])
    if fam == "mochiko":
        MAP = {"m2": "sftval-mochi-fresh-adam-r20-step1000-r2", "m3": "sftval-mochi-fresh-adam-r10-step1000", "m4": "sftval-mochi-fresh-adam-r05-step1000", "m5": "sftval-mochi-muonh-r20-step1000", "m7": "sftval-mochi-bank100x-step1000", "m8": "sftval-mochi-684v4e-step1000"}
        def mm(name):
            m = mv[name]["metrics"]; src = [k for k in m if k.startswith("eval_dropless/sft/source/") and k.count("/") >= 4 and "identity" not in k and not k.endswith("macro_loss") and not k.endswith("micro_loss")]
            leaf = [k for k in src if not any(o != k and o.startswith(k[:-5]) for o in src)]
            return m, leaf
        mb, leaf = mm("sftval-mochi-base-step393491")
        print("  Mochi leaf sets used:", len(leaf), [k.split("/")[-2] for k in leaf])
        bmac = float(np.mean([mb[k] for k in leaf])); print("  Mochi base: sft %.4f identity %.4f non-identity macro %.4f; ladder macro trend -> 6144: %.3f" % (mb["eval_dropless/sft/loss"], mb["eval_dropless/sft/source/identity-data/loss"], bmac, pl(sorted(base), [macro(base[w]) for w in sorted(base)], 6144)))
        ws = sorted(base); fm, mm_, fp, mp = [], [], [], []
        for rid, name in MAP.items():
            m, _ = mm(name); meas_macro = float(np.mean([m[k] for k in leaf])) / bmac; meas_sft = m["eval_dropless/sft/loss"] / mb["eval_dropless/sft/loss"]
            f_macro = pl(ws, [T[rid][w]["macro"] for w in ws], 6144); f_sft = pl(ws, [T[rid][w]["sft"] for w in ws], 6144)
            fm.append(f_macro); mm_.append(meas_macro); fp.append(f_sft); mp.append(meas_sft)
            print("  %s updates %s | non-identity %s -> %.3f vs %.3f (%+.3f) | pooled %s -> %.3f vs %.3f (%+.3f) | identity %s vs %.2f" % (rid.upper(), list(steps(rid).values()), [round(T[rid][w]["macro"], 3) for w in ws], f_macro, meas_macro, f_macro - meas_macro, [round(T[rid][w]["sft"], 3) for w in ws], f_sft, meas_sft, f_sft - meas_sft, [round(T[rid][w]["ident"], 2) for w in ws], m["eval_dropless/sft/source/identity-data/loss"]))
        stats("Mochi (6 fresh-start recipes): pooled SFT ratio -> 6144", fp, mp)
        stats("Mochi (6 fresh-start recipes): without identity-data -> 6144", fm, mm_)
        for rid in ("m1", "m9", "m6"): print("  %s non-identity %s -> %.3f | pooled %s | identity %s" % (rid.upper(), [round(T[rid][w]["macro"], 3) for w in ws], pl(ws, [T[rid][w]["macro"] for w in ws], 6144), [round(T[rid][w]["sft"], 3) for w in ws], [round(T[rid][w]["ident"], 2) for w in ws]))
