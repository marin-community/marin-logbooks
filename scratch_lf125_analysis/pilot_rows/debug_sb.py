"""Pilot-row design: each rung reads its Snowball pilot's own rows (same block, seed and source order).

Forecast at width 2560 by a power law through the rungs, no calibration, against the pilot with the same seed.
Usage: debug_sb.py <dump.jsonl>
"""
import collections, json, math, sys
import numpy as np

src = sys.argv[1]
# The design to report: sb = the pilot's rows in 4-sequence updates at the rate over sqrt(8); xu = the pilot's rows in its own 32-sequence update.
MAIN = sys.argv[2] if len(sys.argv) > 2 else "sb"
NAME = {"sb": "pilot rows, 4-sequence updates", "xu": "pilot rows, the pilot's own 32-sequence update"}[MAIN]
rows = [json.loads(l[4:]) for l in open(src) if l.startswith("ROW")]
T = {(k.split(":")[0], int(k.split(":")[1])): v for k, v in json.load(open("sb_targets.json")).items()}
SB_BASE = dict(sft=0.9248, macro=0.6231, ident=3.8906)
K = {"agenttrove": "sft/source/agenttrove", "identity-data": "sft/source/identity-data", "interactive agent": "sft/source/nemotron_sft_v3/agentic_v2/interactive_agent",
     "competitive coding": "sft/source/nemotron_sft_v3/competitive_programming_v2/competitive_coding_python", "finance": "sft/source/nemotron_sft_v3/finance_v1/train",
     "Lean proofs": "sft/source/nemotron_sft_v3/math_proofs_v1/lean", "math": "sft/source/nemotron_sft_v3/math_v3/train", "code (zh)": "sft/source/nemotron_sft_v3/multilingual_v1/code_zh",
     "STEM (ja)": "sft/source/nemotron_sft_v3/multilingual_v1/stem_ja", "science": "sft/source/nemotron_sft_v3/science_v2/vendor"}
SB_BASE_SETS = {"agenttrove": 0.4315, "identity-data": 3.8906, "interactive agent": 0.9557, "competitive coding": 0.7197, "finance": 0.6397, "Lean proofs": 0.3105, "math": 0.6255,
                "code (zh)": 0.3636, "STEM (ja)": 0.8245, "science": 0.7373}
base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == "snowflake"}
runs = collections.defaultdict(dict)
for r in rows:
    if r["family"] == "snowflake" and r["kind"] == "run" and (r["updates"], r["gen"]) in ((1200, "ex"), (1200, "sb"), (150, "xu")):
        runs[(r["gen"], r["recipe"].upper(), r["seed"])][r["width"]] = r["sets"]


def pl(ws, ys, t):
    b, a = np.polyfit(np.log(ws), np.log(ys), 1)
    return math.exp(a + b * math.log(t))


NON = lambda s: [k for k in s if k.startswith("sft/source/") and "identity" not in k and "|" not in k]
macro = lambda s: float(np.mean([s[k]["loss"] for k in NON(s)]))
sft = lambda s: s["sft"]["loss"]
idn = lambda s: s["sft/source/identity-data"]["loss"]
F = dict(sft=sft, macro=macro, ident=idn)


def grp(i):
    return ("Muon-H banks, 1x" if (i <= 8 or i == 27) else "Adam banks" if i <= 13 else "Adam banks at 0.3x-10x" if i <= 16 else "Muon-H banks at 10x-300x" if i <= 19
            else "Muon-H all weights, 3x-100x" if i <= 23 else "Other")


def stats(tag, f, m, quiet=False):
    f, m = np.array(f), np.array(m)
    s, i = np.polyfit(f, m, 1)
    rk = lambda x: np.argsort(np.argsort(x))
    pairs = [(a, b) for a in range(len(f)) for b in range(a + 1, len(f))]
    conc = np.mean([(f[a] - f[b]) * (m[a] - m[b]) > 0 for a, b in pairs])
    d = dict(n=len(f), bias=float(np.mean(f - m)), mae=float(np.mean(abs(f - m))), rmse=float(math.sqrt(np.mean((f - m) ** 2))), slope=float(s), intercept=float(i),
             rho=float(np.corrcoef(rk(f), rk(m))[0, 1]), pairs=float(conc), maxerr=float(np.max(abs(f - m))))
    if not quiet:
        print(f"  {tag:62s} n={d['n']:2d} bias={d['bias']:+.3f} MAE={d['mae']:.3f} RMSE={d['rmse']:.3f} max={d['maxerr']:.3f} slope={d['slope']:.2f} rho={d['rho']:.2f} pairs={d['pairs']:.2f}")
    return d


def build(gen, rid, seed):
    d = runs.get((gen, rid, seed), {})
    ws = sorted(d)
    if len(ws) < 2:
        return None
    out = dict(ws=ws, n=len(ws))
    for name, f in F.items():
        ratios = [f(d[w]) / f(base[w]) for w in ws]
        out[name] = ratios
        out[f"fc_{name}"] = pl(ws, ratios, 2560)
        if len(ws) == 3:
            out[f"inl_{name}"] = pl(ws[:2], ratios[:2], ws[2])
    out["ident_abs"] = [idn(d[w]) for w in ws]
    out["flag"] = any(x > 1.0 for x in out["sft"])
    out["sets"] = {label: dict(ratios=[d[w][key]["loss"] / base[w][key]["loss"] for w in ws]) for label, key in K.items()}
    for label in K:
        out["sets"][label]["fc"] = pl(ws, out["sets"][label]["ratios"], 2560)
    return out


SEEDS = sorted(T, key=lambda k: (int(k[0][1:]), k[1]))
SB = {k: build(MAIN, *k) for k in SEEDS}
OTHER = {k: build("sb" if MAIN == "xu" else "xu", *k) for k in SEEDS}
EX = {k[0]: build("ex", k[0], 0) for k in SEEDS}
have = [k for k in SEEDS if SB[k]]
print(f"{NAME}: {sum(len(runs[(MAIN, *k)]) for k in SEEDS)} runs scored; recipe-seeds with >=2 rungs: {len(have)} of {len(SEEDS)}; with 3 rungs: {sum(SB[k]['n'] == 3 for k in have)}")
if len(have) < 3:
    sys.exit("too few recipe-seeds with two rungs to fit")
meas = {k: dict(sft=T[k]["sft"] / SB_BASE["sft"], macro=T[k]["macro9"] / SB_BASE["macro"], ident=T[k]["ident"] / SB_BASE["ident"]) for k in SEEDS}

# recipe level: average the seeds of a recipe (forecast and measured alike)
recipes = list(dict.fromkeys(k[0] for k in have))
R = {}
for rid in recipes:
    ks = [k for k in have if k[0] == rid]
    all_ks = [k for k in SEEDS if k[0] == rid]
    r = dict(group=grp(int(rid[1:])), seeds=[k[1] for k in ks], flag=any(SB[k]["flag"] for k in ks), three=all(SB[k]["n"] == 3 for k in ks), complete=len(ks) == len(all_ks))
    for name in F:
        r[f"fc_{name}"] = float(np.mean([SB[k][f"fc_{name}"] for k in ks]))
        r[f"meas_{name}"] = float(np.mean([meas[k][name] for k in ks]))
        r[f"meas_all_{name}"] = float(np.mean([meas[k][name] for k in all_ks]))
        r[f"ex_{name}"] = EX[rid][f"fc_{name}"] if EX[rid] else None
        r[f"top_{name}"] = float(np.mean([SB[k][name][-1] for k in ks]))
    r["ex_flag"] = EX[rid]["flag"] if EX[rid] else None
    R[rid] = r
ok = [r for r in recipes if not R[r]["flag"]]
flagged = [r for r in recipes if R[r]["flag"]]
print("flagged on the ladder (a rung ends above its starting loss):", flagged)
S = {}
for name, title in (("sft", "all SFT sets (identity-data included)"), ("macro", "without identity-data (9 sources)"), ("ident", "identity-data alone")):
    print(f"== {title}: forecast at 2560, no calibration, unflagged recipes")
    S[f"sb_{name}"] = stats(NAME + " vs same-seed pilot", [R[r][f"fc_{name}"] for r in ok], [R[r][f"meas_{name}"] for r in ok])
    exok = [r for r in ok if R[r][f"ex_{name}"] is not None]
    S[f"ex_{name}"] = stats("apportioned rows (earlier same-rows design) vs recipe mean", [R[r][f"ex_{name}"] for r in exok], [R[r][f"meas_all_{name}"] for r in exok])
    S[f"top_{name}"] = stats("same design, largest rung alone (no extrapolation)", [R[r][f"top_{name}"] for r in ok], [R[r][f"meas_{name}"] for r in ok])
    null = [np.mean([R[q][f"meas_{name}"] for q in ok if q != r]) for r in ok]
    S[f"null_{name}"] = float(np.mean([abs(a - R[r][f"meas_{name}"]) for a, r in zip(null, ok)]))
    print(f"  guessing the average of the other recipes: MAE {S[f'null_{name}']:.3f}")
    tie = [r for r in ok if R[r]["meas_sft"] < 0.60]
    if len(tie) > 2:
        S[f"tie_{name}"] = stats(f"near-ties ({len(tie)} recipes with measured all-set ratio < 0.60)", [R[r][f"fc_{name}"] for r in tie], [R[r][f"meas_{name}"] for r in tie])
        nt = [np.mean([R[q][f"meas_{name}"] for q in tie if q != r]) for r in tie]
        S[f"tie_null_{name}"] = float(np.mean([abs(a - R[r][f"meas_{name}"]) for a, r in zip(nt, tie)]))
        print(f"  near-ties, guessing the average: MAE {S[f'tie_null_{name}']:.3f}")
three = [k for k in have if SB[k]["n"] == 3 and not SB[k]["flag"]]
if three:
    print("== in-ladder: d512,d768 -> d1024, pilot rows (unflagged recipe-seeds)")
    S["inl_sft"] = stats("all SFT sets", [SB[k]["inl_sft"] for k in three], [SB[k]["sft"][2] for k in three])
    S["inl_macro"] = stats("without identity-data", [SB[k]["inl_macro"] for k in three], [SB[k]["macro"][2] for k in three])
    S["inl_ident"] = stats("identity-data alone", [SB[k]["inl_ident"] for k in three], [SB[k]["ident"][2] for k in three])
print("== by family, all SFT sets: mean error pilot rows | apportioned rows")
for g in dict.fromkeys(R[r]["group"] for r in ok):
    k = [r for r in ok if R[r]["group"] == g]
    e = [R[r]["ex_sft"] - R[r]["meas_all_sft"] for r in k if R[r]["ex_sft"] is not None]
    print(f"  {g:28s} n={len(k)}  {np.mean([R[r]['fc_sft'] - R[r]['meas_sft'] for r in k]):+.3f} | {np.mean(e) if e else float('nan'):+.3f}")
o = sorted(ok, key=lambda r: R[r]["fc_sft"])
best = min(R[r]["meas_sft"] for r in ok)
S["regret1"] = float(R[o[0]]["meas_sft"] - best)
S["regret3"] = float(min(R[r]["meas_sft"] for r in o[:3]) - best)
print("== selection (all SFT sets): forecast top-5", [(r, round(R[r]["fc_sft"], 3), round(R[r]["meas_sft"], 3)) for r in o[:5]], "| measured top-5", sorted(ok, key=lambda r: R[r]["meas_sft"])[:5])
print(f"   loss given up: top pick {S['regret1']:.3f}, best of top 3 {S['regret3']:.3f}")
print("== seed pairs (same recipe, two pilot seeds): forecast vs measured, all sets | identity ratio")
for rid in ("S1", "S9"):
    for k in [k for k in have if k[0] == rid]:
        print(f"  {rid} seed {k[1]}: {SB[k]['fc_sft']:.3f} vs {meas[k]['sft']:.3f} ({SB[k]['fc_sft'] - meas[k]['sft']:+.3f}) | {SB[k]['fc_ident']:.3f} vs {meas[k]['ident']:.3f} | 9-source {SB[k]['fc_macro']:.3f} vs {meas[k]['macro']:.3f}")
both = [k for k in have if OTHER[k] and OTHER[k]["n"] == SB[k]["n"] and not SB[k]["flag"]]
if both:
    oname = "4-sequence updates" if MAIN == "xu" else "32-sequence update"
    print(f"== the two pilot-row designs on the {len(both)} unflagged recipe-seeds that have both (same rungs): this design | {oname}")
    for name, title in (("sft", "all SFT sets"), ("macro", "without identity-data"), ("ident", "identity-data alone")):
        stats(f"{title}: this design", [SB[k][f"fc_{name}"] for k in both], [meas[k][name] for k in both])
        stats(f"{title}: {oname}", [OTHER[k][f"fc_{name}"] for k in both], [meas[k][name] for k in both])
    print("   per rung, ratio in this design minus the other (all sets | 9-source | identity):")
    for k in both:
        o = OTHER[k]; s_ = SB[k]
        print("   %-4s s%d" % k, " ".join("d%d %+.3f|%+.3f|%+.3f" % (w, s_["sft"][i] - o["sft"][i], s_["macro"][i] - o["macro"][i], s_["ident"][i] - o["ident"][i]) for i, w in enumerate(s_["ws"])))
# per set, for recipe-seeds whose pilot has a per-set score file
P = collections.defaultdict(lambda: dict(sb=[], ex=[], meas=[]))
for k in have:
    sets = T[k].get("sets")
    if not sets or SB[k]["flag"]:
        continue
    for label, key in K.items():
        P[label]["sb"].append(SB[k]["sets"][label]["fc"])
        P[label]["meas"].append(sets[key] / SB_BASE_SETS[label])
        if EX[k[0]]:
            P[label]["ex"].append(EX[k[0]]["sets"][label]["fc"])
print(f"== per set ({len(P['agenttrove']['sb'])} unflagged recipe-seeds with per-set pilot scores): mean error / MAE, pilot rows | apportioned rows")
PS = {}
for label in K:
    p = P[label]
    if not p["sb"]:
        continue
    a, m = np.array(p["sb"]), np.array(p["meas"])
    e = np.array(p["ex"]) if len(p["ex"]) == len(m) else None
    PS[label] = dict(sb_bias=float(np.mean(a - m)), sb_mae=float(np.mean(abs(a - m))), ex_bias=float(np.mean(e - m)) if e is not None else None, ex_mae=float(np.mean(abs(e - m))) if e is not None else None, n=len(m))
    tail = f"{PS[label]['ex_bias']:+.3f} / {PS[label]['ex_mae']:.3f}" if e is not None else "n/a"
    print(f"  {label:20s} {PS[label]['sb_bias']:+.3f} / {PS[label]['sb_mae']:.3f} | {tail}")
print("\nper recipe-seed: all-sets ratio by rung -> forecast vs pilot (error) | 9-source (error) | identity ratio by rung -> forecast vs pilot | apportioned all-sets forecast")
for k in have:
    s = SB[k]
    exf = EX[k[0]]["fc_sft"] if EX[k[0]] else float("nan")
    print("  %-4s s%d %-27s %s -> %.3f vs %.3f (%+.3f)%s | %.3f vs %.3f (%+.3f) | id %s -> %.3f vs %.3f | ex %.3f" % (
        k[0], k[1], grp(int(k[0][1:])), [round(x, 3) for x in s["sft"]], s["fc_sft"], meas[k]["sft"], s["fc_sft"] - meas[k]["sft"], " FLAG" if s["flag"] else "",
        s["fc_macro"], meas[k]["macro"], s["fc_macro"] - meas[k]["macro"], [round(x, 3) for x in s["ident"]], s["fc_ident"], meas[k]["ident"], exf))
json.dump(dict(SB={f"{k[0]}:{k[1]}": v for k, v in SB.items() if v}, R=R, S=S, PS=PS, meas={f"{k[0]}:{k[1]}": v for k, v in meas.items()}, flagged=flagged), open(f"debug_{MAIN}.json", "w"))
