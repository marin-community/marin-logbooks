"""Within-ladder holdout: fit d512-d1024, forecast d1536, compare with the measured d1536 ratio. Mochiko only (4 rungs)."""
import json, math, collections
import numpy as np
rows = [json.loads(l[4:]) for l in open("dump.jsonl") if l.startswith("ROW")]
base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == "mochiko"}
TIER = {512: {15: "0.5x", 30: "1x", 60: "2x", 93: "full"}, 768: {45: "0.5x", 90: "1x", 180: "2x", 271: "full"},
        1024: {120: "0.5x", 240: "1x", 480: "2x", 725: "full"}, 1536: {345: "0.5x", 690: "1x", 1380: "2x", 2153: "full"}}
runs = collections.defaultdict(dict)
for r in rows:
    if r["kind"] == "run" and r["family"] == "mochiko":
        key = (r["recipe"], TIER[r["width"]][r["updates"]], r["seed"], r["gen"])
        runs[key][r["width"]] = r["sets"]["sft"]["loss"]
bs = {w: base[w]["sft"]["loss"] for w in base}
def forms(ws, ratio, target):
    lw = np.log(ws); r = np.array(ratio); b = np.array([bs[w] for w in ws]); after = r * b
    out = {}
    s, i = np.polyfit(lw, np.log(r), 1); out["ratio, power law in width"] = math.exp(i + s * math.log(target))
    s, i = np.polyfit(lw, r, 1); out["ratio, linear in log width"] = i + s * math.log(target)
    s, i = np.polyfit(b, r, 1); out["ratio, linear in base loss"] = i + s * bs[target]
    s, i = np.polyfit(np.log(b), np.log(r), 1); out["ratio, power law in base loss"] = math.exp(i + s * math.log(bs[target]))
    s, i = np.polyfit(b, after, 1); out["loss after, linear in base loss"] = (i + s * bs[target]) / bs[target]
    s, i = np.polyfit(np.log(b), np.log(after), 1); out["loss after, power law in base loss"] = math.exp(i + s * math.log(bs[target])) / bs[target]
    out["ratio, last rung carried forward"] = r[-1]
    return out
errs = collections.defaultdict(list); per = collections.defaultdict(lambda: collections.defaultdict(list))
for (rec, tier, seed, gen), by_w in runs.items():
    if gen == "old" and rec != "m1f" and rec != "m1": continue  # exact reruns for M2-M9; old gens only for the M1 budget scan
    if gen == "exact" and rec == "m1f": continue  # the 1x M1 exists in both; keep the old scan for all tiers
    if not all(w in by_w for w in (512, 768, 1024, 1536)): continue
    ws = [512, 768, 1024]; ratio = [by_w[w] / bs[w] for w in ws]; truth = by_w[1536] / bs[1536]
    for name, pred in forms(ws, ratio, 1536).items():
        errs[name].append(pred - truth); per[name][(rec, tier)].append(pred - truth)
print(f"{'form':38s} {'n':>4s} {'bias':>7s} {'MAE':>6s} {'share forecast too low':>23s}")
for name, e in errs.items():
    e = np.array(e); print(f"{name:38s} {len(e):4d} {e.mean():+7.3f} {np.abs(e).mean():6.3f} {np.mean(e < 0):23.0%}")
print("\nper recipe/tier mean error, power law in width vs linear in base loss")
for k in sorted(per["ratio, power law in width"]):
    print(k, round(float(np.mean(per["ratio, power law in width"][k])), 3), round(float(np.mean(per["ratio, linear in base loss"][k])), 3), round(float(np.mean(per["loss after, linear in base loss"][k])), 3))
json.dump({k: [float(x) for x in v] for k, v in errs.items()}, open("rung_holdout.json", "w"))
