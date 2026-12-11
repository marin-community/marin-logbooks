"""Compare held-out SFT loss and replay loss as predictors of each score, on the Snowball checkpoints that have both."""
import csv, json, math
from collections import defaultdict


def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    saa, sbb = sum((p - ma) ** 2 for p in a), sum((q - mb) ** 2 for q in b)
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / math.sqrt(saa * sbb) if saa and sbb else float("nan")


def spearman(a, b):
    return pearson(rank(a), rank(b))


def row(group, name, pts, items=None):
    xs, xr, y = [p["x"] for p in pts], [p["xr"] for p in pts], [p["y"] for p in pts]
    rs, rr, rx = spearman(xs, y), spearman(xr, y), spearman(xs, xr)
    # Spearman partial correlations: each loss with the other held fixed.
    den_s, den_r = math.sqrt((1 - rx**2) * (1 - rr**2)), math.sqrt((1 - rx**2) * (1 - rs**2))
    ps = (rs - rr * rx) / den_s if den_s else float("nan")
    pr = (rr - rs * rx) / den_r if den_r else float("nan")
    f = lambda v: None if v != v else round(v, 2)
    return dict(group=group, name=name, n=len(pts), items=items, rho_sft=f(rs), rho_replay=f(rr), partial_sft=f(ps), partial_replay=f(pr))


def build(points, pe_points):
    rows = []
    for panel, name in (("micro", "Micro210, 14-source mean"), ("mini", "mini-eval, pooled")):
        pts = [p for p in points if p["panel"] == panel and p.get("xr") is not None]
        rows.append(row("aggregate", name, pts))
    by = defaultdict(list)
    for p in pe_points:
        if p["model"] == "snowball" and p.get("xr") is not None:
            by[(p["suite"], p["eval"])].append(p)
    for (suite, ev), pts in by.items():
        if len(pts) >= 6 and suite != "mini-agent":
            rows.append(row(suite, ev, pts, max(p["items"] for p in pts)))
    return rows


if __name__ == "__main__":
    num = lambda r, ks: {k: (float(v) if k in ks and v != "" else (None if k in ks else v)) for k, v in r.items()}
    pts = [num(r, ("x", "xr", "y")) for r in csv.DictReader(open("points.csv"))]
    pe = [num(r, ("x", "xr", "y", "items")) for r in csv.DictReader(open("pereval_points.csv"))]
    rows = build(pts, pe)
    for r in rows: print(f'{r["group"]:10s} {r["name"]:28s} n={r["n"]:2d} sft={r["rho_sft"]} replay={r["rho_replay"]} partial sft={r["partial_sft"]} replay={r["partial_replay"]}')
    for g in ("micro210", "mini-chat"):
        rs = [r for r in rows if r["group"] == g and r["rho_sft"] is not None]
        print(g, len(rs), "stronger |rho| with SFT loss:", sum(abs(r["rho_sft"]) > abs(r["rho_replay"]) for r in rs),
              "sft negative:", sum(r["rho_sft"] < 0 for r in rs), "replay negative:", sum(r["rho_replay"] < 0 for r in rs))
