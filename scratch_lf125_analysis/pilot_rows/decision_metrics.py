"""Decision metrics for the #125 verdict, from data already scored."""
import json, math, sys
import numpy as np

rng = np.random.default_rng(0)
d = json.load(open("debug_sb.json")); R = d["R"]; SB = d["SB"]
xu = json.load(open("debug_xu.json"))["R"]
out = {}

def loo_guess(meas):
    meas = np.array(meas); n = len(meas)
    return (meas.sum() - meas) / (n - 1)

def auc(fc_good, fc_bad):
    wins = sum((a < b) + 0.5 * (a == b) for a in fc_good for b in fc_bad)
    return wins / (len(fc_good) * len(fc_bad))

def spearman(x, y):
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(rk(np.array(x)), rk(np.array(y)))[0, 1])

def screen(tag, names, fc, meas, cut=0.60):
    fc, meas = np.array(fc), np.array(meas)
    g = loo_guess(meas)
    ef, eg = np.abs(fc - meas), np.abs(g - meas)
    diffs = eg - ef
    boot = [np.mean(rng.choice(diffs, size=len(diffs), replace=True)) for _ in range(20000)]
    good = meas < cut
    order_f = np.argsort(fc); order_m = np.argsort(meas)
    pick = int(order_f[0])
    res = dict(n=len(fc), mae=float(ef.mean()), guess_mae=float(eg.mean()), forecast_closer_on=int((ef < eg).sum()),
               mae_gain=float(diffs.mean()), mae_gain_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
               share_boot_gain_positive=float(np.mean(np.array(boot) > 0)), rho=spearman(fc, meas),
               competitive=int(good.sum()), auc_competitive=float(auc(fc[good], fc[~good])) if good.any() and (~good).any() else None,
               pick=names[pick], pick_measured=float(meas[pick]), best=names[int(order_m[0])], best_measured=float(meas.min()),
               regret=float(meas[pick] - meas.min()), pick_measured_rank=int(np.where(order_m == pick)[0][0]) + 1,
               top3_forecast=[names[i] for i in order_f[:3]], top3_measured=[names[i] for i in order_m[:3]],
               top5_overlap=len(set(order_f[:5]) & set(order_m[:5])),
               # screen: keep the forecast's better half, how many of the measured top 5 survive
               top5_kept_by_best_half=len(set(order_f[: len(fc) // 2]) & set(order_m[:5])),
               worst_third_caught=len(set(order_f[-(len(fc) // 3):]) & set(order_m[-(len(fc) // 3):])), third=len(fc) // 3)
    # forecast-vs-measured for misclassification at the cut with no calibration
    res["below_cut_forecast_and_measured"] = int(((fc < cut) & good).sum()); res["forecast_below_cut"] = int((fc < cut).sum())
    out[tag] = res
    print("== %s: n=%d MAE %.3f vs guess %.3f | closer on %d/%d | gain %.3f CI [%.3f, %.3f] P(gain>0)=%.3f | rho %.2f | AUC(<%.2f: %d) %s" % (
        tag, res["n"], res["mae"], res["guess_mae"], res["forecast_closer_on"], res["n"], res["mae_gain"], *res["mae_gain_ci95"], res["share_boot_gain_positive"], res["rho"], cut, res["competitive"],
        "%.3f" % res["auc_competitive"] if res["auc_competitive"] is not None else "n/a"))
    print("   pick %s measured %.3f (rank %d of %d) | best %s %.3f | regret %.3f | top3 forecast %s vs measured %s | top5 overlap %d | best-half keeps %d of measured top 5 | worst third caught %d of %d | forecast<cut %d, of which measured<cut %d" % (
        res["pick"], res["pick_measured"], res["pick_measured_rank"], res["n"], res["best"], res["best_measured"], res["regret"], res["top3_forecast"], res["top3_measured"], res["top5_overlap"], res["top5_kept_by_best_half"],
        res["worst_third_caught"], res["third"], res["forecast_below_cut"], res["below_cut_forecast_and_measured"]))

keep = [k for k in R if not R[k]["flag"]]
screen("snowball exact-row, all SFT sets, 20 kept", keep, [R[k]["fc_sft"] for k in keep], [R[k]["meas_sft"] for k in keep])
allk = list(R)
screen("snowball exact-row, all SFT sets, all 21", allk, [R[k]["fc_sft"] for k in allk], [R[k]["meas_sft"] for k in allk])
screen("snowball exact-row, without identity-data, 20 kept", keep, [R[k]["fc_macro"] for k in keep], [R[k]["meas_macro"] for k in keep], cut=0.75)
xk = [k for k in xu if not xu[k]["flag"]]
screen("snowball 32-row update, all SFT sets, 10 kept", xk, [xu[k]["fc_sft"] for k in xk], [xu[k]["meas_sft"] for k in xk])
screen("same 10 with 4-row updates", xk, [R[k]["fc_sft"] for k in xk], [R[k]["meas_sft"] for k in xk])

# family means
groups = {}
for k in keep: groups.setdefault(R[k]["group"], []).append(k)
print("== families (kept): measured mean / forecast mean / n")
fam = []
for g, ks in groups.items():
    fam.append((g, float(np.mean([R[k]["meas_sft"] for k in ks])), float(np.mean([R[k]["fc_sft"] for k in ks])), len(ks)))
for g, m, f, n in sorted(fam, key=lambda t: t[1]): print("   %-34s %.3f / %.3f / %d" % (g, m, f, n))
out["families"] = [dict(group=g, measured=m, forecast=f, n=n) for g, m, f, n in fam]
out["family_rho"] = spearman([f for _, _, f, _ in fam], [m for _, m, _, _ in fam])
print("   family rank correlation %.2f" % out["family_rho"])

# rung-subset sensitivity at Snowball (recipe-seed level)
def pl(ws, ys, t):
    b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t))
meas = d["meas"]; sens = {"all": [], "narrow2": [], "wide2": [], "widest_alone": []}
for k, v in SB.items():
    if v["flag"] or len(v["ws"]) < 3: continue
    m = meas[k]["sft"]
    sens["all"].append(pl(v["ws"], v["sft"], 2560) - m); sens["narrow2"].append(pl(v["ws"][:2], v["sft"][:2], 2560) - m)
    sens["wide2"].append(pl(v["ws"][1:], v["sft"][1:], 2560) - m); sens["widest_alone"].append(v["sft"][2] - m)
out["snowball_rung_subsets"] = {k: dict(n=len(v), bias=float(np.mean(v)), mae=float(np.mean(np.abs(v)))) for k, v in sens.items()}
print("== Snowball rung subsets (recipe-seeds, kept):", {k: (round(v["bias"], 3), round(v["mae"], 3), v["n"]) for k, v in out["snowball_rung_subsets"].items()})
swing = [abs(pl(v["ws"][:2], v["sft"][:2], 2560) - pl(v["ws"][1:], v["sft"][1:], 2560)) for v in SB.values() if not v["flag"] and len(v["ws"]) == 3]
out["snowball_narrow_vs_wide_swing"] = dict(median=float(np.median(swing)), max=float(np.max(swing)))
print("   narrow-two vs wide-two forecast swing: median %.3f max %.3f" % (np.median(swing), np.max(swing)))
json.dump(out, open("final/decision_metrics.json", "w"), indent=1)
