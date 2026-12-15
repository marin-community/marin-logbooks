"""Same-rows pilots (Snowball's 4,800 rows as 1,200 updates of 4 sequences, LR 2e-5/sqrt(8)): forecast at 2560, no calibration."""
import json, math, collections, sys, numpy as np
src = sys.argv[1] if len(sys.argv) > 1 else "dump7.jsonl"
rows = [json.loads(l[4:]) for l in open(src) if l.startswith("ROW")]
base = {r["width"]: r["sets"] for r in rows if r["kind"] == "base" and r["family"] == "snowflake"}
runs = collections.defaultdict(dict)
for r in rows:
    if r["family"] == "snowflake" and r["kind"] == "run" and r["gen"] in ("ex", "v3", "v4") and r["seed"] == 0: runs[(r["gen"], r["recipe"])][(r["width"], r["updates"])] = r["sets"]
def pl(ws, ys, t): b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t))
ORDER = ["agenttrove", "identity-data", "interactive agent", "competitive coding", "finance", "Lean proofs", "math", "code (zh)", "STEM (ja)", "science"]
K = dict(zip(ORDER, ["sft/source/agenttrove", "sft/source/identity-data", "sft/source/nemotron_sft_v3/agentic_v2/interactive_agent", "sft/source/nemotron_sft_v3/competitive_programming_v2/competitive_coding_python", "sft/source/nemotron_sft_v3/finance_v1/train",
     "sft/source/nemotron_sft_v3/math_proofs_v1/lean", "sft/source/nemotron_sft_v3/math_v3/train", "sft/source/nemotron_sft_v3/multilingual_v1/code_zh", "sft/source/nemotron_sft_v3/multilingual_v1/stem_ja", "sft/source/nemotron_sft_v3/science_v2/vendor"]))
SBb = dict(zip(ORDER, [0.4315, 3.8906, 0.9557, 0.7197, 0.6397, 0.3105, 0.6255, 0.3636, 0.8245, 0.7373]))
SBset = {"S1": dict(zip(ORDER, [0.3128, 1.8695, 0.7022, 0.6619, 0.5981, 0.2312, 0.5265, 0.3393, 0.7292, 0.6678])), "S9": dict(zip(ORDER, [0.2700, 1.0484, 0.5117, 0.6445, 0.3306, 0.1795, 0.5071, 0.3298, 0.6861, 0.6326]))}
di = json.load(open("debug_identity.json"))["res"]
NON = [k for k in ORDER if k != "identity-data"]
macro = lambda s: float(np.mean([s[K[k]]["loss"] for k in NON]))
out = {}
for rid, st3 in (("S1", {512: 13, 768: 38, 1024: 93}), ("S9", {512: 13, 768: 38, 1024: 93}), ("S18", {512: 13, 768: 38, 1024: 93}), ("S22", {512: 13, 768: 38, 1024: 93})):
    ex = {w: s for (w, u), s in runs[("ex", rid.lower())].items()}; ws = sorted(ex)
    if len(ws) < 2: continue
    v4 = {w: runs[("v4", rid.lower())].get((w, u)) for w, u in st3.items()}; v3 = {w: runs[("v3", rid.lower())].get((w, u)) for w, u in st3.items()}
    def fc(d, f, widths): 
        widths = [w for w in widths if d.get(w)]; return pl(widths, [f(d[w]) / f(base[w]) for w in widths], 2560)
    sft = lambda s: s["sft"]["loss"]; idn = lambda s: s[K["identity-data"]]["loss"]
    row = dict(ws=ws, sft=[sft(ex[w]) / sft(base[w]) for w in ws], macro=[macro(ex[w]) / macro(base[w]) for w in ws], ident=[idn(ex[w]) for w in ws],
               fc_sft=fc(ex, sft, ws), fc_macro=fc(ex, macro, ws), meas_sft=di[rid]["meas_sft"], meas_macro=di[rid]["meas_macro"],
               fc_sft_v3=fc(v3, sft, ws), fc_macro_v3=fc(v3, macro, ws), fc_sft_v4=fc(v4, sft, ws), fc_macro_v4=fc(v4, macro, ws))
    out[rid] = row
    print(f"== {rid}: rungs {ws}")
    print("   all SFT sets:      same-rows %s -> %.3f | Snowball %.3f (%+.3f) || same rungs, short pilot: earlier rate %.3f (%+.3f), corrected rate %.3f (%+.3f)" % (" ".join("%.3f" % x for x in row["sft"]), row["fc_sft"], row["meas_sft"], row["fc_sft"] - row["meas_sft"], row["fc_sft_v3"], row["fc_sft_v3"] - row["meas_sft"], row["fc_sft_v4"], row["fc_sft_v4"] - row["meas_sft"]))
    print("   without identity:  same-rows %s -> %.3f | Snowball %.3f (%+.3f) || earlier rate %.3f (%+.3f), corrected rate %.3f (%+.3f)" % (" ".join("%.3f" % x for x in row["macro"]), row["fc_macro"], row["meas_macro"], row["fc_macro"] - row["meas_macro"], row["fc_macro_v3"], row["fc_macro_v3"] - row["meas_macro"], row["fc_macro_v4"], row["fc_macro_v4"] - row["meas_macro"]))
    print("   identity-data loss by rung:", [round(x, 2) for x in row["ident"]], "(base", [round(idn(base[w]), 2) for w in ws], ")")
    if rid in SBset:
        row["sets"] = {}
        for k in ORDER:
            rr = [ex[w][K[k]]["loss"] / base[w][K[k]]["loss"] for w in ws]; f = pl(ws, rr, 2560); m = SBset[rid][k] / SBb[k]
            f4 = pl(ws, [v4[w][K[k]]["loss"] / base[w][K[k]]["loss"] for w in ws], 2560)
            row["sets"][k] = dict(rungs=rr, fc=f, meas=m, fc_v4=f4)
            print("      %-19s %s -> %.3f | %.3f | %+.3f   (short pilot, corrected rate: %+.3f)" % (k, " ".join("%.3f" % x for x in rr), f, m, f - m, f4 - m))
E = [out[r]["fc_sft"] - out[r]["meas_sft"] for r in out]; M = [out[r]["fc_macro"] - out[r]["meas_macro"] for r in out]
print("\nsummary over %d recipes: all sets mean error %+.3f, mean abs %.3f | without identity mean error %+.3f, mean abs %.3f" % (len(out), np.mean(E), np.mean(np.abs(E)), np.mean(M), np.mean(np.abs(M))))
print("same recipes, short pilots: all sets earlier rate %+.3f, corrected %+.3f | without identity earlier %+.3f, corrected %+.3f" % (np.mean([out[r]["fc_sft_v3"] - out[r]["meas_sft"] for r in out]), np.mean([out[r]["fc_sft_v4"] - out[r]["meas_sft"] for r in out]), np.mean([out[r]["fc_macro_v3"] - out[r]["meas_macro"] for r in out]), np.mean([out[r]["fc_macro_v4"] - out[r]["meas_macro"] for r in out])))
json.dump(out, open("debug_ex.json", "w"))
