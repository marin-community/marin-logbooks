"""Which held-out sets carry the differences between recipes, and where the ladder has skill per set.

Run from the directory that holds the refit outputs (debug_sb.json, sb_targets.json, mk262_fit.json); writes
final/set_decomposition.json there.
"""
import json, math
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
out = {}

def decompose(tag, sets, share, ratios):
    """ratios: recipe -> {set: ratio}; share: set -> share of the starting loss. Var of the share-weighted ratio by set."""
    names = list(ratios)
    M = np.array([[ratios[r][s] for s in sets] for r in names]); c = np.array([share[s] for s in sets])
    total = M @ c
    var = total.var()
    contrib = {s: float(c[i] * np.cov(M[:, i], total, bias=True)[0, 1] / var) for i, s in enumerate(sets)}
    spread = {s: float(M[:, i].max() - M[:, i].min()) for i, s in enumerate(sets)}
    sd = {s: float(M[:, i].std()) for i, s in enumerate(sets)}
    out[tag] = dict(recipes=names, weighted_ratio={n: float(t) for n, t in zip(names, total)}, variance_share=contrib, range=spread, sd=sd, share=share)
    print("== %s: %d recipes, weighted ratio range %.3f to %.3f" % (tag, len(names), total.min(), total.max()))
    for s in sorted(sets, key=lambda s: -contrib[s]):
        print("   %-22s share of starting loss %.3f | ratio range across recipes %.3f (sd %.3f) | share of between-recipe variance %+.3f" % (s, share[s], spread[s], sd[s], contrib[s]))
    return contrib

# ---- Mochi: six pilots with per-set scores
t = json.load(open(Path(__file__).with_name("mochi_targets.json")))["losses"]
fit = json.load(open("mk262_fit.json"))
NAME = {"sft/pooled": "pooled small sources", "sft/source/agenttrove": "agenttrove", "sft/source/identity-data": "identity-data",
        "sft/source/nemotron_sft_v3/agentic_v2/interactive_agent": "interactive agent",
        "sft/source/nemotron_sft_v3/competitive_programming_v2/competitive_coding_python": "competitive coding",
        "sft/source/nemotron_sft_v3/finance_v1/train": "finance", "sft/source/nemotron_sft_v3/math_proofs_v1/lean": "Lean proofs",
        "sft/source/nemotron_sft_v3/math_v3/train": "math", "sft/source/nemotron_sft_v3/multilingual_v1/code_zh": "code (zh)",
        "sft/source/nemotron_sft_v3/multilingual_v1/stem_ja": "STEM (ja)", "sft/source/nemotron_sft_v3/science_v2/vendor": "science"}
msets = list(NAME.values())
mshare = fit["share_of_all_sets_start"]
mr = {p.upper(): {NAME[k]: t[p][k] / t["base"][k] for k in NAME} for p in ("m2", "m3", "m4", "m5", "m7", "m8")}
cm = decompose("Mochi, six pilots", msets, mshare, mr)
REPEAT = ("finance", "interactive agent")
print("   finance + interactive agent: %.3f | + identity-data: %.3f | seven other sources + pooled: %.3f" % (
    sum(cm[s] for s in REPEAT), sum(cm[s] for s in REPEAT + ("identity-data",)), sum(v for s, v in cm.items() if s not in REPEAT + ("identity-data",))))
out["Mochi, six pilots"]["groups"] = dict(repeat=sum(cm[s] for s in REPEAT), identity=cm["identity-data"], rest=sum(v for s, v in cm.items() if s not in REPEAT + ("identity-data",)))

# ---- Snowball: the 13 pilots with per-set scores, all eleven sets, real token counts
T = json.load(open("sb_targets.json"))
SB_BASE_SETS = {"agenttrove": 0.4315, "identity-data": 3.8906, "interactive agent": 0.9557, "competitive coding": 0.7197, "finance": 0.6397, "Lean proofs": 0.3105, "math": 0.6255,
                "code (zh)": 0.3636, "STEM (ja)": 0.8245, "science": 0.7373}
SB_BASE_ALL = 0.9248
K = {v: k for k, v in NAME.items()}
rows = [json.loads(line[4:]) for line in open("dump21.jsonl") if line.startswith("ROW ")]
snow_tokens = {NAME[k]: v["tokens"] for k, v in next(r for r in rows if r["family"] == "snowflake" and r["kind"] == "base")["sets"].items() if k in NAME}
total = sum(snow_tokens.values())
# The pooled set's starting loss at Snowball, from the all-set starting loss and the ten source sets.
sbase = dict(SB_BASE_SETS)
sbase["pooled small sources"] = (SB_BASE_ALL * total - sum(snow_tokens[s] * SB_BASE_SETS[s] for s in SB_BASE_SETS)) / snow_tokens["pooled small sources"]
ssets = list(sbase)
sshare = {s: snow_tokens[s] * sbase[s] / (total * SB_BASE_ALL) for s in ssets}
sr = {k: {s: v["sets"][K[s]] / sbase[s] for s in ssets} for k, v in T.items() if v.get("sets")}
key = "Snowball, 13 pilots with per-set scores, 11 sets"
cs = decompose(key, ssets, sshare, sr)
THREE = REPEAT + ("identity-data",)
out[key]["groups"] = dict(repeat=sum(cs[s] for s in REPEAT), identity=cs["identity-data"], rest=sum(v for s, v in cs.items() if s not in THREE))
out[key]["pooled_start_by_closure"] = sbase["pooled small sources"]
loo = []
for drop in sr:
    M = np.array([[sr[r][s] for s in ssets] for r in sr if r != drop]); c = np.array([sshare[s] for s in ssets]); tot = M @ c
    loo.append(sum(float(c[i] * np.cov(M[:, i], tot, bias=True)[0, 1] / tot.var()) for i, s in enumerate(ssets) if s in THREE))
out[key]["three_set_share"] = sum(cs[s] for s in THREE)
out[key]["three_set_share_leave_one_pilot_out"] = [min(loo), max(loo)]
print("   three sets: %.3f (leave one pilot out: %.3f to %.3f); pooled start by closure %.4f" % (out[key]["three_set_share"], min(loo), max(loo), sbase["pooled small sources"]))
# Mochi without M5
mr5 = {p: v for p, v in mr.items() if p != "M5"}
c5 = decompose("Mochi, five pilots without M5", msets, mshare, mr5)
out["Mochi, five pilots without M5"]["groups"] = dict(repeat=sum(c5[s] for s in REPEAT), identity=c5["identity-data"], rest=sum(v for s, v in c5.items() if s not in THREE))

# ---- per-set forecast skill at Snowball against the per-set guess (exact-row pilots)
d = json.load(open("debug_sb.json")); SB = d["SB"]
rows = [k for k in sr if k in SB and not SB[k]["flag"]]
source_sets = list(SB_BASE_SETS)
print("== Snowball exact-row, per set, %d pilots: forecast MAE | guess MAE | measured range" % len(rows))
skill = {}
for s in SB_BASE_SETS:
    m = np.array([sr[k][s] for k in rows]); f = np.array([SB[k]["sets"][s]["fc"] for k in rows])
    g = (m.sum() - m) / (len(m) - 1)
    skill[s] = dict(forecast_mae=float(np.abs(f - m).mean()), guess_mae=float(np.abs(g - m).mean()), bias=float((f - m).mean()), range=float(m.max() - m.min()),
                    rho=float(np.corrcoef(np.argsort(np.argsort(f)), np.argsort(np.argsort(m)))[0, 1]))
    print("   %-20s %.3f | %.3f | range %.3f | bias %+.3f | rank corr %.2f" % (s, skill[s]["forecast_mae"], skill[s]["guess_mae"], skill[s]["range"], skill[s]["bias"], skill[s]["rho"]))
out["snowball_per_set_skill"] = dict(pilots=rows, sets=skill)
# the seven other source sets as one measure, and the three sets as one measure
for tag, group in (("seven other sources", [s for s in source_sets if s not in REPEAT + ("identity-data",)]), ("finance + interactive agent", list(REPEAT)), ("identity-data", ["identity-data"])):
    w = np.array([SB_BASE_SETS[s] for s in group])
    m = np.array([[sr[k][s] for s in group] for k in rows]) @ w / w.sum()
    f = np.array([[SB[k]["sets"][s]["fc"] for s in group] for k in rows]) @ w / w.sum()
    g = (m.sum() - m) / (len(m) - 1)
    out["snowball_per_set_skill"][tag] = dict(forecast_mae=float(np.abs(f - m).mean()), guess_mae=float(np.abs(g - m).mean()), range=float(m.max() - m.min()), bias=float((f - m).mean()))
    print("   [%s] forecast MAE %.3f | guess MAE %.3f | measured range %.3f | bias %+.3f" % (tag, np.abs(f - m).mean(), np.abs(g - m).mean(), m.max() - m.min(), (f - m).mean()))
m_all = np.array([d["meas"][k]["sft"] for k in rows]); f_all = np.array([SB[k]["fc_sft"] for k in rows]); g_all = (m_all.sum() - m_all) / (len(m_all) - 1)
out["snowball_per_set_skill"]["all SFT sets"] = dict(forecast_mae=float(np.abs(f_all - m_all).mean()), guess_mae=float(np.abs(g_all - m_all).mean()), range=float(m_all.max() - m_all.min()))
print("   [all SFT sets] forecast MAE %.3f | guess MAE %.3f | range %.3f" % (np.abs(f_all - m_all).mean(), np.abs(g_all - m_all).mean(), m_all.max() - m_all.min()))
json.dump(out, open("final/set_decomposition.json", "w"), indent=1)
