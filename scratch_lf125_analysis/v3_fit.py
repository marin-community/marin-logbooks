"""#125 matched reruns (v3): forecasts against measured large runs, original ratio fit and loss-floor fit."""
import json, math, collections, itertools
import numpy as np
rows = [json.loads(l[4:]) for l in open("dump3.jsonl") if l.startswith("ROW")]
meas = json.load(open("measured.json"))
base = {(r["family"], r["width"]): r["sets"]["sft"]["loss"] for r in rows if r["kind"] == "base"}
runs = collections.defaultdict(dict)  # (family, gen, recipe, seed) -> {width: (updates, loss)}
for r in rows:
    if r["kind"] == "run": runs[(r["family"], r["gen"], r["recipe"], r["seed"], r["updates"])][r["width"]] = r["sets"]["sft"]["loss"]
def collect(family, gen, recipe, steps):  # steps: {width: updates}
    out = collections.defaultdict(dict)
    for (f, g, rec, seed, u), by_w in runs.items():
        if f == family and g == gen and rec == recipe:
            for w, loss in by_w.items():
                if steps.get(w) == u: out[seed][w] = loss
    return out
def fit(by_w, ws, target_w, target_base, fam, E):
    q = [(by_w[w] - E) / (base[(fam, w)] - E) for w in ws]
    if min(q) <= 0: return float("nan")
    s, i = np.polyfit(np.log(ws), np.log(q), 1)
    return (E + math.exp(i + s * math.log(target_w)) * (target_base - E)) / target_base
def spearman(a, b):
    return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
def pairs(a, b):
    p = list(itertools.combinations(range(len(a)), 2)); return sum((a[i] - a[j]) * (b[i] - b[j]) > 0 for i, j in p) / len(p)
out = {}
# ---------------- Mochiko ----------------
F = {512: 93, 768: 271, 1024: 725, 1536: 2153}
def msteps(rid):
    if rid == "M1": return dict(F)
    share, batch = (25.2 / 318.8, 24) if rid == "M9" else (8.39 / 318.8, 16)
    return {w: round(share * f * 64 / batch) for w, f in F.items()}
mdata = {rid: collect("mochiko", "v3", rid.lower(), msteps(rid)) for rid in [f"M{i}" for i in range(1, 10)]}
print("Mochiko v3 seeds with all four rungs:", {k: sum(len(v) == 4 for v in d.values()) for k, d in mdata.items()})
# within-ladder holdout on v3 (fit d512-d1024, forecast d1536)
print("\nMochiko v3 within-ladder holdout (d1536 from d512-d1024):")
hold = {}
for E in (0.0, 0.10, 0.15, 0.20, 0.25):
    e = np.array([fit(v, [512, 768, 1024], 1536, base[("mochiko", 1536)], "mochiko", E) - v[1536] / base[("mochiko", 1536)] for d in mdata.values() for v in d.values() if len(v) == 4])
    hold[E] = (float(e.mean()), float(np.mean(e < 0)), len(e)); print(f"  floor {E:.2f}: bias {e.mean():+.4f}  MAE {np.abs(e).mean():.4f}  too low {np.mean(e < 0):.0%}  n={len(e)}")
mo = []
for rid, d in mdata.items():
    full = [v for v in d.values() if len(v) == 4]
    if not full: continue
    m = meas[rid]["sft"] / 0.595
    rec = dict(recipe=rid, measured=round(m, 3), seeds=len(full))
    for name, E in (("ratio", 0.0), ("floor", 0.15)):
        f = [fit(v, [512, 768, 1024, 1536], 6144, 0.595, "mochiko", E) for v in full]
        rec[name] = round(float(np.mean(f)), 3); rec[name + "_sd"] = round(float(np.std(f, ddof=1)) if len(f) > 1 else 0.0, 3)
    rec["rungs"] = {w: round(float(np.mean([v[w] / base[("mochiko", w)] for v in full])), 3) for w in (512, 768, 1024, 1536)}
    mo.append(rec); print(rec)
for name in ("ratio", "floor"):
    f = np.array([r[name] for r in mo]); m = np.array([r["measured"] for r in mo])
    print(f"Mochiko v3 {name}: bias {np.mean(f - m):+.3f} MAE {np.mean(np.abs(f - m)):.3f} too low {(f < m).sum()}/{len(m)} spearman {spearman(f, m):.2f} pairs {pairs(f, m):.2f}")
out["mochiko"] = mo; out["mochiko_holdout"] = {str(k): v for k, v in hold.items()}
# ---------------- Snowflake ----------------
sn = []
for i in range(1, 28):
    rid = f"S{i}"; long = meas[rid]["updates"] == "500"
    new = {512: 43, 768: 125} if long else {512: 13, 768: 38}; old = {512: 100, 768: 290} if long else {512: 30, 768: 87}
    m = meas[rid]["sft"] / 0.925; rec = dict(recipe=rid, name=meas[rid]["recipe"], measured=round(m, 3))
    for tag, gen, steps in (("old", "exact", old), ("v3", "v3", new)):
        d = [v for v in collect("snowflake", gen, rid.lower(), steps).values() if len(v) == 2]
        rec[tag + "_seeds"] = len(d)
        if d:
            f = [fit(v, [512, 768], 4096, 0.925, "snowflake", 0.0) for v in d]
            rec[tag] = round(float(np.mean(f)), 3); rec[tag + "_sd"] = round(float(np.std(f, ddof=1)) if len(f) > 1 else 0.0, 3)
            rec[tag + "_rungs"] = {w: round(float(np.mean([v[w] / base[("snowflake", w)] for v in d])), 3) for w in (512, 768)}
    sn.append(rec)
for tag in ("old", "v3"):
    ok = [r for r in sn if tag in r]; f = np.array([r[tag] for r in ok]); m = np.array([r["measured"] for r in ok])
    lin = np.array([np.polyval(np.polyfit(np.delete(f, i), np.delete(m, i), 1), f[i]) for i in range(len(f))])
    print(f"Snowflake {tag}: n={len(ok)} bias {np.mean(f - m):+.3f} MAE {np.mean(np.abs(f - m)):.3f} too low {(f < m).sum()}/{len(m)} spearman {spearman(f, m):.2f} pairs {pairs(f, m):.2f} | linear-calibrated LORO MAE {np.mean(np.abs(lin - m)):.3f}")
for r in sn: print(r["recipe"], r["measured"], r.get("old"), r.get("v3"), r.get("v3_rungs"), r.get("v3_seeds"))
out["snowflake"] = sn
json.dump(out, open("v3_fit.json", "w"), indent=0)
