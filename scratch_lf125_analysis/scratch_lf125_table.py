"""#125 Mochiko forecast table: held-out SFT loss ratio (after SFT / base) per run, power-law fit in width to d6144."""
import collections, csv, io, json, math, re, sys
import fsspec
import numpy as np

OUT = "s3://marin-us-east-02a/marin/experiments/ladder-forecast-125/loss-eval"
BASE_DIRS = [OUT, "s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval"]
WIDTHS = (512, 768, 1024, 1536)
HERO = 6144
HERO_BASE = 0.595
MEASURED = {"m1": 0.301, "m1f": 0.301, "m2": 0.342, "m3": 0.334, "m4": 0.336, "m5": 0.373, "m6": 0.338, "m7": 0.351, "m8": 0.346, "m9": 0.319}
TIERS = {512: {15: "0.5x", 30: "1x", 60: "2x", 93: "full"}, 768: {45: "0.5x", 90: "1x", 180: "2x", 271: "full"},
         1024: {120: "0.5x", 240: "1x", 480: "2x", 725: "full"}, 1536: {345: "0.5x", 690: "1x", 1380: "2x", 2153: "full"}}
fs = fsspec.filesystem("s3")

def sft_loss(path):
    nll = tok = 0.0
    with fs.open(path, "r") as f:
        for row in csv.DictReader(f):
            if row["set"].startswith("sft/"):
                nll += float(row["nll"]); tok += float(row["tokens"])
    return nll / tok

files = {}
for d in BASE_DIRS:
    for p in fs.ls(d):
        if p.endswith(".csv"):
            files.setdefault(p.rsplit("/", 1)[1][:-4], "s3://" + p)
BASE_DIR = "s3://marin-us-east-02a/marin/experiments/mix25-lr-sweep/loss-eval-levanter"
base = {w: sft_loss(f"{BASE_DIR}/h_d{w}_base.csv") for w in WIDTHS}
print("BASE", {w: round(v, 4) for w, v in base.items()}, flush=True)
pat = re.compile(r"^(m\d+f?)-d(\d+)-u(\d+)-s(\d)(-v2)?$")
ratios = collections.defaultdict(dict)  # (gen, rec, tier, seed) -> {w: ratio}
for name, path in files.items():
    m = pat.match(name)
    if not m: continue
    rec, w, u, s, v2 = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4)), bool(m.group(5))
    if w not in base: continue
    tier = TIERS[w].get(u, f"u{u}")
    ratios[("exact" if v2 else "old", rec, tier, s)][w] = sft_loss(path) / base[w]
rows = collections.defaultdict(list)
rung = collections.defaultdict(lambda: collections.defaultdict(list))
for (gen, rec, tier, s), by_w in ratios.items():
    for w, r in by_w.items(): rung[(gen, rec, tier)][w].append(r)
    if len(by_w) < 4: continue
    x = np.log(sorted(by_w)); y = np.log([by_w[w] for w in sorted(by_w)])
    b, a = np.polyfit(x, y, 1)
    rows[(gen, rec, tier)].append(math.exp(a + b * math.log(HERO)))
print("| Gen | Recipe | Tier | Seeds | Forecast | sd | Measured | d512 | d768 | d1024 | d1536 |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for key in sorted(rung):
    gen, rec, tier = key; f = rows.get(key, [])
    means = [f"{np.mean(rung[key][w]):.3f}" if rung[key].get(w) else "-" for w in WIDTHS]
    print(f"| {gen} | {rec} | {tier} | {len(f)} | {np.mean(f):.3f} | {np.std(f, ddof=1) if len(f)>1 else 0:.3f} | {MEASURED.get(rec, float('nan'))/HERO_BASE:.3f} | " + " | ".join(means) + " |" if f else f"| {gen} | {rec} | {tier} | 0 | - | - | - | " + " | ".join(means) + " |")
