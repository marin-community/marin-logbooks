"""Floor model: (loss_after - E) / (base - E) follows a power law in width. E is tuned on the within-ladder d1536 holdout only."""
import json, math, collections
import numpy as np
rows = [json.loads(l[4:]) for l in open("dump.jsonl") if l.startswith("ROW")]
meas = json.load(open("measured.json"))
base = {r["width"]: r["sets"]["sft"]["loss"] for r in rows if r["kind"] == "base" and r["family"] == "mochiko"}
TIER = {512: {15: "0.5x", 30: "1x", 60: "2x", 93: "full"}, 768: {45: "0.5x", 90: "1x", 180: "2x", 271: "full"},
        1024: {120: "0.5x", 240: "1x", 480: "2x", 725: "full"}, 1536: {345: "0.5x", 690: "1x", 1380: "2x", 2153: "full"}}
runs = collections.defaultdict(dict)
for r in rows:
    if r["kind"] == "run" and r["family"] == "mochiko":
        runs[(r["recipe"], TIER[r["width"]][r["updates"]], r["seed"], r["gen"])][r["width"]] = r["sets"]["sft"]["loss"]
def keep(k):
    rec, tier, seed, gen = k
    return (gen == "exact" and rec != "m1f") or (gen == "old" and rec == "m1f")
sel = {k: v for k, v in runs.items() if keep(k) and all(w in v for w in (512, 768, 1024, 1536))}
def predict(by_w, ws, target_w, target_base, E):
    q = [(by_w[w] - E) / (base[w] - E) for w in ws]
    if min(q) <= 0: return float("nan")
    s, i = np.polyfit(np.log(ws), np.log(q), 1)
    return (E + math.exp(i + s * math.log(target_w)) * (target_base - E)) / target_base
print("E     holdout bias  holdout MAE  share too low")
best = None
for E in [0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]:
    e = np.array([predict(v, [512, 768, 1024], 1536, base[1536], E) - v[1536] / base[1536] for v in sel.values()])
    e = e[~np.isnan(e)]
    print(f"{E:4.2f}  {e.mean():+.4f}      {np.abs(e).mean():.4f}       {np.mean(e < 0):.0%}  n={len(e)}")
    if best is None or abs(e.mean()) < abs(best[1]): best = (E, e.mean())
E = best[0]; print("chosen floor E =", E)
HERO_W, HERO_BASE = 6144, 0.595
print("\nrecipe  tier  floor-fit forecast  power-law forecast  measured")
out = []
for rid in [f"M{i}" for i in range(1, 10)]:
    lab = "m1f" if rid == "M1" else rid.lower(); tier = "full" if rid == "M1" else "1x"
    fl = [predict(v, [512, 768, 1024, 1536], HERO_W, HERO_BASE, E) for k, v in sel.items() if k[0] == lab and k[1] == tier]
    pl = [predict(v, [512, 768, 1024, 1536], HERO_W, HERO_BASE, 0.0) for k, v in sel.items() if k[0] == lab and k[1] == tier]
    m = meas[rid]["sft"] / HERO_BASE
    out.append((rid, float(np.mean(fl)), float(np.mean(pl)), m)); print(rid, tier, round(np.mean(fl), 3), round(np.mean(pl), 3), round(m, 3), len(fl))
f = np.array([o[1] for o in out]); p = np.array([o[2] for o in out]); m = np.array([o[3] for o in out])
print("floor fit: bias %+.3f MAE %.3f too low %d/9 | power law: bias %+.3f MAE %.3f too low %d/9" % ((f - m).mean(), np.abs(f - m).mean(), (f < m).sum(), (p - m).mean(), np.abs(p - m).mean(), (p < m).sum()))
json.dump(dict(E=E, rows=out), open("floor_fit.json", "w"))

# Budget slope under the floor fit, from the M1 scan (old-generation tiers), then correct M2-M9 to Mochi's budget share.
share = {"0.5x": 15 / 93, "1x": 30 / 93, "2x": 60 / 93, "full": 1.0}
tf = {t: float(np.mean([predict(v, [512, 768, 1024, 1536], HERO_W, HERO_BASE, E) for k, v in sel.items() if k[0] == "m1f" and k[1] == t])) for t in share}
print("\nM1 floor-fit forecast by tier", {t: round(v, 3) for t, v in tf.items()})
slope = np.polyfit(np.log2([share[t] for t in share]), [tf[t] for t in share], 1)[0]; print("slope per doubling", round(float(slope), 4))
large = {"M1": 1.0, **{f"M{i}": 8.39 / 318.8 for i in range(2, 9)}, "M9": 25.2 / 318.8}
final = []
for rid, fl, pl, m in out:
    adj = fl if rid == "M1" else fl + slope * (math.log2(large[rid]) - math.log2(30 / 93))
    final.append(dict(recipe=rid, powerlaw=round(pl, 3), floor=round(fl, 3), floor_budget=round(float(adj), 3), measured=round(m, 3)))
    print(final[-1])
a = np.array([r["floor_budget"] for r in final]); m = np.array([r["measured"] for r in final])
print("floor + budget: bias %+.3f MAE %.3f too low %d/9" % ((a - m).mean(), np.abs(a - m).mean(), (a < m).sum()))
ra = np.argsort(np.argsort(a)); rm = np.argsort(np.argsort(m)); print("spearman", round(float(np.corrcoef(ra, rm)[0, 1]), 2))
json.dump(dict(E=E, slope=float(slope), rows=final), open("floor_fit.json", "w"))
