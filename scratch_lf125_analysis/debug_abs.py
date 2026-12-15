"""Compare ratio and absolute forecasts of the non-identity SFT loss for both ladders; no calibration anywhere."""
import json, math, collections, numpy as np
rows = [json.loads(l[4:]) for l in open("dump5.jsonl") if l.startswith("ROW")]
mv = json.load(open("mochi_sftval.json")); meas = json.load(open("measured.json")); di = json.load(open("debug_identity.json"))
def pl(ws, ys, t): b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t))
def stats(tag, f, m):
    f, m = np.array(f), np.array(m); s, i = np.polyfit(f, m, 1); rk = lambda x: np.argsort(np.argsort(x))
    print(f"  {tag:66s} n={len(f):2d} bias={np.mean(f-m):+.3f} ({100*np.mean(f/m-1):+.0f}%) MAE={np.mean(abs(f-m)):.3f} slope={s:.2f} rho={np.corrcoef(rk(f), rk(m))[0,1]:.2f}")
SRC = lambda sets: [k for k in sets if k.startswith("sft/source/") and "identity" not in k and "|" not in k]
def macro(sets): return float(np.mean([sets[k]["loss"] for k in SRC(sets)]))
out = {}
for fam, T in (("mochiko", 6144), ("snowflake", 2560)):
    base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == fam}
    runs = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["family"] == fam and r["kind"] == "run" and r["gen"] == "v3": runs[r["recipe"]][(r["width"], r["updates"])].append(macro(r["sets"]))
    ws = sorted(base); bm = {w: macro(base[w]) for w in ws}
    if fam == "mochiko":
        F = {512: 93, 768: 271, 1024: 725, 1536: 2153}
        steps = lambda rid: {w: round(8.39 / 318.8 * f * 64 / 16) for w, f in F.items()}
        MAP = {"m2": "sftval-mochi-fresh-adam-r20-step1000-r2", "m3": "sftval-mochi-fresh-adam-r10-step1000", "m4": "sftval-mochi-fresh-adam-r05-step1000", "m5": "sftval-mochi-muonh-r20-step1000", "m7": "sftval-mochi-bank100x-step1000", "m8": "sftval-mochi-684v4e-step1000"}
        mb = mv["sftval-mochi-base-step393491"]["metrics"]; leaf = [k for k in mb if k.startswith("eval_dropless/sft/source/") and "identity" not in k and k.endswith("/loss") and not any(o != k and o.startswith(k[:-5] + "/") for o in mb)]
        leaf = [k for k in leaf if sum(1 for o in mb if o.startswith(k[:-5])) == 1]
        LB = float(np.mean([mb[k] for k in leaf])); large = {r: float(np.mean([mv[n]["metrics"][k] for k in leaf])) for r, n in MAP.items()}
    else:
        steps = lambda rid: {512: 43, 768: 125, 1024: 309} if meas[rid.upper()]["updates"] == "500" else {512: 13, 768: 38, 1024: 93}
        LB = 0.6231; large = {r.lower(): di["res"][r]["meas_macro"] * LB for r in di["res"]}
    print(f"== {fam} -> width {T}; large base (non-identity macro) {LB:.4f}; ladder bases {[round(bm[w], 3) for w in ws]} -> trend at {T}: {pl(ws, [bm[w] for w in ws], T):.3f} ({100*(pl(ws, [bm[w] for w in ws], T)/LB-1):+.0f}% vs large)")
    fr, fa, mr, ma, ids = [], [], [], [], []
    for rid, lv in large.items():
        d = {w: float(np.mean(runs[rid][(w, u)])) for w, u in steps(rid).items() if runs[rid].get((w, u))}
        w_ = sorted(d)
        fr.append(pl(w_, [d[w] / bm[w] for w in w_], T)); fa.append(pl(w_, [d[w] for w in w_], T)); mr.append(lv / LB); ma.append(lv); ids.append(rid)
    stats("ratio to base: fit ratio in width (current method)", fr, mr)
    stats("absolute loss: fit post-SFT loss in width", fa, ma)
    stats("absolute fit, shown as ratio to the large model's base", [x / LB for x in fa], mr)
    out[fam] = dict(ids=ids, fc_ratio=fr, fc_abs=fa, meas_ratio=mr, meas_abs=ma, large_base=LB)
    if fam == "snowflake":
        sel = [i for i, r in enumerate(ids) if len(steps(r)) == 3 and runs[r].get((1024, steps(r)[1024]))]
        stats("  16 with d1024: ratio fit", [fr[i] for i in sel], [mr[i] for i in sel]); stats("  16 with d1024: absolute fit", [fa[i] for i in sel], [ma[i] for i in sel])
json.dump(out, open("debug_abs.json", "w"))
