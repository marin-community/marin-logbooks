"""All 150-update Snowball recipes on the same-rows design: forecast at width 2560, no calibration, against Snowball."""
import json, math, collections, sys, numpy as np
src = sys.argv[1]
rows = [json.loads(l[4:]) for l in open(src) if l.startswith("ROW")]
meas = json.load(open("measured.json")); di = json.load(open("debug_identity.json"))["res"]
base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == "snowflake"}
runs = collections.defaultdict(dict)
for r in rows:
    if r["family"] == "snowflake" and r["kind"] == "run" and r["seed"] == 0: runs[(r["gen"], r["recipe"])][(r["width"], r["updates"])] = r["sets"]
def pl(ws, ys, t): b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t))
NON = lambda s: [k for k in s if k.startswith("sft/source/") and "identity" not in k and "|" not in k]
macro = lambda s: float(np.mean([s[k]["loss"] for k in NON(s)])); sft = lambda s: s["sft"]["loss"]; idn = lambda s: s["sft/source/identity-data"]["loss"]
def grp(i): return "Muon-H banks, 1x" if (i <= 8 or i == 27) else "Adam banks" if i <= 13 else "Adam banks at 0.3x-10x" if i <= 16 else "Muon-H banks at 10x-300x" if i <= 19 else "Muon-H all weights, 3x-100x" if i <= 23 else "Other"
ids = [f"S{i}" for i in range(1, 28) if meas[f"S{i}"]["updates"] == "150"]
ST = {512: 13, 768: 38, 1024: 93}
def stats(tag, f, m):
    f, m = np.array(f), np.array(m); s, i = np.polyfit(f, m, 1); rk = lambda x: np.argsort(np.argsort(x))
    pairs = [(a, b) for a in range(len(f)) for b in range(a + 1, len(f))]; conc = np.mean([(f[a] - f[b]) * (m[a] - m[b]) > 0 for a, b in pairs])
    d = dict(n=len(f), bias=float(np.mean(f - m)), mae=float(np.mean(abs(f - m))), rmse=float(math.sqrt(np.mean((f - m) ** 2))), slope=float(s), intercept=float(i), rho=float(np.corrcoef(rk(f), rk(m))[0, 1]), pairs=float(conc), maxerr=float(np.max(abs(f - m))))
    print(f"  {tag:58s} n={d['n']:2d} bias={d['bias']:+.3f} MAE={d['mae']:.3f} RMSE={d['rmse']:.3f} max={d['maxerr']:.3f} slope={d['slope']:.2f} intercept={d['intercept']:+.3f} rho={d['rho']:.2f} pairs={d['pairs']:.2f}")
    return d
R = {}
for rid in ids:
    ex = {w: s for (w, u), s in runs[("ex", rid.lower())].items()}
    if len(ex) < 2: continue
    ws = sorted(ex); v3 = {w: runs[("v3", rid.lower())].get((w, u)) for w, u in ST.items()}; v4 = {w: runs[("v4", rid.lower())].get((w, u)) for w, u in ST.items()}
    def fc(d, f, widths):
        widths = [w for w in widths if d.get(w)]; return pl(widths, [f(d[w]) / f(base[w]) for w in widths], 2560) if len(widths) >= 2 else float("nan")
    R[rid] = dict(group=grp(int(rid[1:])), ws=ws, sft=[sft(ex[w]) / sft(base[w]) for w in ws], macro=[macro(ex[w]) / macro(base[w]) for w in ws], ident=[idn(ex[w]) for w in ws],
                  fc_sft=fc(ex, sft, ws), fc_macro=fc(ex, macro, ws), fc_sft2=fc(ex, sft, [512, 768]), fc_macro2=fc(ex, macro, [512, 768]),
                  meas_sft=meas[rid]["sft"] / 0.925, meas_macro=di[rid]["meas_macro"] if rid in di else None,
                  short3_sft=fc(v3, sft, ws), short3_macro=fc(v3, macro, ws), short4_sft=fc(v4, sft, ws), short4_macro=fc(v4, macro, ws))
ok = list(R); three = [r for r in ok if len(R[r]["ws"]) == 3]; pm = [r for r in ok if R[r]["meas_macro"] is not None]
print("recipes:", len(ok), "with three rungs:", len(three), "| two-rung only:", [r for r in ok if len(R[r]['ws']) == 2])
S = {}
print("== all SFT sets (identity-data included), forecast at 2560, no calibration")
S["same_sft"] = stats("same rows, rungs available", [R[r]["fc_sft"] for r in ok], [R[r]["meas_sft"] for r in ok])
S["same_sft2"] = stats("same rows, d512+d768 only", [R[r]["fc_sft2"] for r in ok], [R[r]["meas_sft"] for r in ok])
S["short3_sft"] = stats("short pilot, earlier rate, same rungs", [R[r]["short3_sft"] for r in ok], [R[r]["meas_sft"] for r in ok])
S["short4_sft"] = stats("short pilot, corrected rate, same rungs", [R[r]["short4_sft"] for r in ok], [R[r]["meas_sft"] for r in ok])
S["top_sft"] = stats("same rows, largest rung alone (no extrapolation)", [R[r]["sft"][-1] for r in ok], [R[r]["meas_sft"] for r in ok])
nl = [np.mean([R[q]["meas_sft"] for q in ok if q != r]) for r in ok]; print("  guessing the average of the other recipes: MAE %.3f" % np.mean([abs(a - R[r]["meas_sft"]) for a, r in zip(nl, ok)])); S["null_sft"] = float(np.mean([abs(a - R[r]["meas_sft"]) for a, r in zip(nl, ok)]))
if three:
    S["same_sft_3"] = stats("same rows, recipes with three rungs", [R[r]["fc_sft"] for r in three], [R[r]["meas_sft"] for r in three])
print("== without identity-data (9 sources)")
S["same_macro"] = stats("same rows, rungs available", [R[r]["fc_macro"] for r in pm], [R[r]["meas_macro"] for r in pm])
S["short3_macro"] = stats("short pilot, earlier rate", [R[r]["short3_macro"] for r in pm], [R[r]["meas_macro"] for r in pm])
S["short4_macro"] = stats("short pilot, corrected rate", [R[r]["short4_macro"] for r in pm], [R[r]["meas_macro"] for r in pm])
if three:
    print("== in-ladder: d512,d768 -> d1024, same rows")
    S["inl_sft"] = stats("all SFT sets", [pl([512, 768], R[r]["sft"][:2], 1024) for r in three], [R[r]["sft"][2] for r in three])
    S["inl_macro"] = stats("without identity-data", [pl([512, 768], R[r]["macro"][:2], 1024) for r in three], [R[r]["macro"][2] for r in three])
print("== by family, all SFT sets: mean error same rows | short pilot earlier | corrected")
for g in dict.fromkeys(R[r]["group"] for r in ok):
    k = [r for r in ok if R[r]["group"] == g]; print(f"  {g:28s} n={len(k)}  {np.mean([R[r]['fc_sft']-R[r]['meas_sft'] for r in k]):+.3f} | {np.mean([R[r]['short3_sft']-R[r]['meas_sft'] for r in k]):+.3f} | {np.mean([R[r]['short4_sft']-R[r]['meas_sft'] for r in k]):+.3f}")
o = sorted(ok, key=lambda r: R[r]["fc_sft"]); best = min(R[r]["meas_sft"] for r in ok)
print("== selection (all SFT sets): forecast top-5", [(r, round(R[r]["fc_sft"], 3), round(R[r]["meas_sft"], 3)) for r in o[:5]], "| measured top-5", sorted(ok, key=lambda r: R[r]["meas_sft"])[:5])
print("   loss given up: top pick %.3f, best of top 3 %.3f" % (R[o[0]]["meas_sft"] - best, min(R[r]["meas_sft"] for r in o[:3]) - best)); S["regret1"] = float(R[o[0]]["meas_sft"] - best); S["regret3"] = float(min(R[r]["meas_sft"] for r in o[:3]) - best)
print("\nper recipe: all-sets ratio by rung -> forecast vs Snowball (error) | 9-source forecast vs Snowball (error) | identity loss by rung")
for r in ok: print("  %-4s %-27s %s -> %.3f vs %.3f (%+.3f) | %.3f vs %s (%s) | id %s" % (r, R[r]["group"], [round(x, 3) for x in R[r]["sft"]], R[r]["fc_sft"], R[r]["meas_sft"], R[r]["fc_sft"] - R[r]["meas_sft"], R[r]["fc_macro"], "%.3f" % R[r]["meas_macro"] if R[r]["meas_macro"] else "n/a", "%+.3f" % (R[r]["fc_macro"] - R[r]["meas_macro"]) if R[r]["meas_macro"] else "n/a", [round(x, 2) for x in R[r]["ident"]]))
json.dump(dict(R=R, S=S), open("debug_ex_all.json", "w"))
