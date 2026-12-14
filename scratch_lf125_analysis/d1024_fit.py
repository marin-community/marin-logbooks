"""Refit Snowball forecasts with the d1024 Snowflake rung for the 16 Muon-H recipes; compare with the two-rung fit on the same recipes."""
import json, math, collections, numpy as np
rows = [json.loads(l[4:]) for l in open("dump5.jsonl") if l.startswith("ROW")]
meas = json.load(open("measured.json"))
base = {r["width"]: r["sets"]["sft"]["loss"] for r in rows if r["kind"] == "base" and r["family"] == "snowflake"}
print("bases", {w: round(v, 3) for w, v in sorted(base.items())})
runs = collections.defaultdict(dict)
for r in rows:
    if r["family"] == "snowflake" and r["kind"] == "run" and r["gen"] == "v3": runs[(r["recipe"], r["seed"])][(r["width"], r["updates"])] = r["sets"]["sft"]["loss"]
ids = [f"S{i}" for i in list(range(1, 9)) + [17, 18, 19, 20, 21, 22, 23, 27]]
def steps(rid): return {512: 43, 768: 125, 1024: 309} if meas[rid]["updates"] == "500" else {512: 13, 768: 38, 1024: 93}
def pl(ws, ys, t): b, a = np.polyfit(np.log(ws), np.log(ys), 1); return math.exp(a + b * math.log(t))
def spearman(a, b): return float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
def loro(f, m): return np.array([np.polyval(np.polyfit(np.delete(f, i), np.delete(m, i), 1), f[i]) for i in range(len(f))])
out = {}
for rid in ids:
    st = steps(rid); R = {w: [runs[(rid.lower(), s)].get((w, u)) for s in range(3)] for w, u in st.items()}
    R = {w: [v / base[w] for v in vs if v is not None] for w, vs in R.items()}
    mean = {w: float(np.mean(v)) for w, v in R.items()}
    out[rid] = dict(n=[len(R[w]) for w in sorted(R)], r512=mean[512], r768=mean[768], r1024=mean[1024], two=pl([512, 768], [mean[512], mean[768]], 4096), three=pl([512, 768, 1024], [mean[w] for w in (512, 768, 1024)], 4096),
                    top=mean[1024], last2=pl([768, 1024], [mean[768], mean[1024]], 4096), meas=meas[rid]["sft"] / 0.925)
    print(rid, out[rid]["n"], " ".join(f"{k}={out[rid][k]:.3f}" for k in ("r512", "r768", "r1024", "two", "three", "last2", "meas")))
m = np.array([out[r]["meas"] for r in ids]); nl = np.array([np.mean(np.delete(m, i)) for i in range(len(m))])
for k in ("two", "three", "last2", "top", "r768"):
    f = np.array([out[r][k] for r in ids]); c = loro(f, m)
    print(f"{k:6s} rho={spearman(f, m):.2f} rawMAE={np.mean(abs(f - m)):.3f} bias={np.mean(f - m):+.3f} calMAE={np.mean(abs(c - m)):.3f} calRMSE={math.sqrt(np.mean((c - m) ** 2)):.3f} null={np.mean(abs(nl - m)):.3f} slope={np.polyfit(f, m, 1)[0]:.2f}")
json.dump(out, open("d1024_fit.json", "w"))
