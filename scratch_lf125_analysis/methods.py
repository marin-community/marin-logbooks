"""Compare forecasting methods for #125 ladder -> large-model held-out SFT loss, with leave-one-recipe-out holdout."""
import json, math, itertools, collections
import numpy as np

rows = [json.loads(l[4:]) for l in open("dump.jsonl") if l.startswith("ROW")]
meas = json.load(open("measured.json"))
FAM = {
    "mochiko": dict(hero_w=6144, base_sft=0.595, base_pre=0.620, recipes=[f"M{i}" for i in range(1, 10)],
                    tier=lambda rid: {512: 93, 768: 271, 1024: 725, 1536: 2153} if rid == "M1" else {512: 30, 768: 90, 1024: 240, 1536: 690},
                    lab=lambda rid: "m1f" if rid == "M1" else rid.lower(), gen="exact"),
    "snowflake": dict(hero_w=4096, base_sft=0.925, base_pre=0.856, recipes=[f"S{i}" for i in range(1, 28)],
                      tier=lambda rid: {512: 100, 768: 290} if meas[rid]["updates"] == "500" else {512: 30, 768: 87},
                      lab=lambda rid: rid.lower(), gen="exact"),
}
base = {(r["family"], r["width"]): r["sets"] for r in rows if r["kind"] == "base"}
runs = collections.defaultdict(dict)  # (family, recipe_label, seed) -> {width: sets}
for r in rows:
    if r["kind"] == "run":
        runs[(r["family"], r["recipe"], r["updates"], r["seed"], r["gen"])][r["width"]] = r["sets"]

def ladder(fam, rid):
    """{seed: {width: (sft_after, pre_after, sft_base, pre_base)}} at the recipe's matched tier."""
    F = FAM[fam]; out = collections.defaultdict(dict)
    for w, u in F["tier"](rid).items():
        for seed in range(3):
            # Old Mochiko M1 runs at u2153/u1380 exist only as gen 'old'; fall back to it for M1's d1536 full tier.
            sets = runs.get((fam, F["lab"](rid), u, seed, F["gen"])) or runs.get((fam, F["lab"](rid), u, seed, "old"))
            if sets and w in sets:
                s = sets[w]; b = base[(fam, w)]
                out[seed][w] = (s["sft"]["loss"], s["pretrain"]["loss"], b["sft"]["loss"], b["pretrain"]["loss"])
    return out

def pl_extrap(ws, ys, target):
    if min(ys) <= 0:
        return float("nan")
    b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(target))

def lin_logw(ws, ys, target):
    b, a = np.polyfit(np.log(ws), ys, 1); return a + b * math.log(target)

# Raw (no large-run information) methods: each returns the forecast SFT-loss ratio (after / large base).
def m_ratio_pl(fam, d):  # current method
    F = FAM[fam]; return np.mean([pl_extrap(sorted(v), [v[w][0] / v[w][2] for w in sorted(v)], F["hero_w"]) for v in d.values() if len(v) >= 2])
def m_ratio_lin(fam, d):
    F = FAM[fam]; return np.mean([lin_logw(sorted(v), [v[w][0] / v[w][2] for w in sorted(v)], F["hero_w"]) for v in d.values() if len(v) >= 2])
def m_abs_pl(fam, d):
    F = FAM[fam]; return np.mean([pl_extrap(sorted(v), [v[w][0] for w in sorted(v)], F["hero_w"]) for v in d.values() if len(v) >= 2]) / F["base_sft"]
def m_pre_norm(fam, d):  # ratio to the base's pretraining loss, rescaled by the large base's ratio of SFT to pretraining loss
    F = FAM[fam]; r = np.mean([pl_extrap(sorted(v), [v[w][0] / v[w][3] for w in sorted(v)], F["hero_w"]) for v in d.values() if len(v) >= 2])
    return r * F["base_pre"] / F["base_sft"]
def m_gain_pl(fam, d):  # absolute improvement (base - after) as a power law in width, applied to the large base
    F = FAM[fam]; g = np.mean([pl_extrap(sorted(v), [v[w][2] - v[w][0] for w in sorted(v)], F["hero_w"]) for v in d.values() if len(v) >= 2])
    return (F["base_sft"] - g) / F["base_sft"]
def m_top_rung(fam, d):  # no extrapolation: the largest rung's ratio
    return np.mean([v[max(v)][0] / v[max(v)][2] for v in d.values() if v])
RAW = dict(ratio_powerlaw=m_ratio_pl, ratio_linear_logw=m_ratio_lin, abs_powerlaw=m_abs_pl, pretrain_normalized=m_pre_norm, gain_powerlaw=m_gain_pl, top_rung_ratio=m_top_rung)

def spearman(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
def pairwise(a, b):
    p = list(itertools.combinations(range(len(a)), 2)); return sum((a[i] - a[j]) * (b[i] - b[j]) > 0 for i, j in p) / len(p)

results = {}
for fam, F in FAM.items():
    rids = [r for r in F["recipes"] if meas[r]["sft"] is not None]
    data = {r: ladder(fam, r) for r in rids}
    rids = [r for r in rids if any(len(v) >= 2 for v in data[r].values())]
    truth = np.array([meas[r]["sft"] / F["base_sft"] for r in rids])
    for name, fn in RAW.items():
        f = np.array([fn(fam, data[r]) for r in rids])
        if np.isnan(f).any():
            results[(fam, name, "raw")] = dict(na=f"{int(np.isnan(f).sum())} recipes have a nonpositive value at some rung", n=len(rids))
            continue
        # Leave-one-recipe-out calibrations learned on the other large runs.
        off = np.array([f[i] + np.mean(np.delete(truth - f, i)) for i in range(len(rids))])
        lin = []
        for i in range(len(rids)):
            b, a = np.polyfit(np.delete(f, i), np.delete(truth, i), 1); lin.append(a + b * f[i])
        lin = np.array(lin)
        for variant, pred in (("raw", f), ("+offset(LORO)", off), ("+affine(LORO)", lin)):
            results[(fam, name, variant)] = dict(mae=float(np.mean(np.abs(pred - truth))), bias=float(np.mean(pred - truth)),
                                                 spearman=spearman(pred, truth), pairwise=pairwise(pred, truth), n=len(rids),
                                                 preds={r: round(float(p), 3) for r, p in zip(rids, pred)})
json.dump({"|".join(k): v for k, v in results.items()}, open("methods_results.json", "w"), indent=0)
for fam in FAM:
    print(f"\n{fam}: n={results[(fam,'ratio_powerlaw','raw')]['n']}")
    print(f"{'method':22s} {'variant':15s} {'MAE':>6s} {'bias':>7s} {'rho':>6s} {'pairs':>6s}")
    for (f2, name, variant), v in results.items():
        if f2 != fam: continue
        if "na" in v: print(f"{name:22s} {variant:15s} n/a: {v['na']}"); continue
        print(f"{name:22s} {variant:15s} {v['mae']:6.3f} {v['bias']:+7.3f} {v['spearman']:6.2f} {v['pairwise']:6.2f}")
