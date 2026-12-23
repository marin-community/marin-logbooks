"""Summarize saved per-excerpt losses and native d2048 norm counts, preserving paired contrasts."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

depths = {"old": 22, "new": 32, "full": 48}
batches = {"old": 11264, "new": 4096, "full": 11264}
names = {"old": "d2048 · 22 layers", "new": "d2048 · 32 layers", "full": "Mochi · 48 layers"}
steps = {"old": [3000, 6000, 9000, 12000, 15000], "new": [16136, 32272], "full": [6000, 12000]}


def save(name, rows):
    if not rows:
        return
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired(a):
    return [float(np.mean(a)), float(1.96 * np.std(a, ddof=1) / np.sqrt(len(a)))]


def read():
    norms = defaultdict(dict)
    losses = defaultdict(dict)
    for f in sorted(Path(".").glob("md-ladder*.log")):
        for line in f.read_text().splitlines():
            if " | LADDER_NORM {" in line or " | FULL_NORM {" in line:
                n = "full" if "FULL_NORM" in line else "old" if "-old-count-" in f.name else "new"
                row = json.loads(line[line.index("{") :])
                key = (n, row["step"])
                l = row["layer"]
                if l in norms[key]:
                    assert norms[key][l] == row
                norms[key][l] = row
            if " | LADDER_LOSS [" in line:
                n, t, a, b, e, values = json.loads(line.split("LADDER_LOSS ")[1])
                x = np.array(values)
                assert x.shape == (64,) and np.isfinite(x).all() and (x > 0).all()
                losses[n, t][a, b, e] = x
    for n in ("new", "old"):
        for path in Path(".").glob(f"md-ladder-{n}-count-*/{n}-*.json"):
            data = json.loads(path.read_text())
            t = data["step"]
            counts = np.array(data["counts"])
            assert counts.shape == (2, depths[n], 384 if n == "old" else 512)
            for val in data["rows"]:
                i = val["layer"]
                assert list(counts[:, i].sum(axis=-1)) == [val["below"], val["strict"]]
                if i in norms[n, t]:
                    assert norms[n, t][i] == val
                norms[n, t][i] = val
    return norms, losses


def main():
    norms, losses = read()
    data = []
    layers = []
    comparisons = []
    for n in depths:
        d = depths[n]
        for t in steps[n]:
            tag = (n, t)
            rows = norms[tag]
            r = losses[tag]
            if len(rows) < 3 and not r:
                continue
            row = dict(
                name=n,
                label=names[n],
                step=t,
                tokens=round(t * batches[n] * 4096 / 1e9, 2),
                depth=d,
                norms=rows,
                losses={},
            )
            for i, entry in sorted(rows.items()):
                assert entry["strict"] <= entry["below"] <= entry["count"]
                layers.append(
                    dict(
                        series=n,
                        step=t,
                        layer=i,
                        neurons=entry["count"],
                        below=entry["below"],
                        strict=entry["strict"],
                        gain=entry["gain"],
                        affected=entry["experts"],
                        median=entry["median"],
                        overlap=entry.get("persist"),
                    )
                )
            if len(r) == 34:
                base = r["intact", 0, 0]

                def delta(path, r=r, base=base):
                    return r[path, 0, 3] - base

                for domain, ix in [("both", slice(None)), ("web", slice(0, 32)), ("code", slice(32, None))]:
                    vals = {f"{p}-{i}-{j}": (x - base) for (p, i, j), x in r.items()}
                    vals["interaction"] = delta("both") - delta("routed") - delta("shared")
                    vals["middle_minus_early"] = vals[f"routed-{d // 2}-{d // 2 + 3}"] - delta("routed")
                    vals["conditional"] = delta("both") - delta("shared")
                    vals["intact"] = base
                    row["losses"][domain] = {k: paired(x[ix]) for k, x in vals.items() if k != "intact-0-0"}
                    for k, (v, hw) in row["losses"][domain].items():
                        comparisons.append(dict(series=n, step=t, domain=domain, mask=k, mean=v, halfwidth=hw))
            data.append(row)
    save("norms.csv", layers)
    save("losses.csv", comparisons)
    Path("study.json").write_text(json.dumps(data))
    for row in data:
        print(
            row["name"],
            row["step"],
            len(row["norms"]),
            [round(100 * x["below"] / x["count"], 3) for x in list(row["norms"].values())[:3]],
            [
                round(row["losses"]["both"][k][0], 5)
                for k in ("intact", "routed-0-1", "routed-0-3", "shared-0-3", "both-0-3", "middle_minus_early")
            ]
            if row["losses"]
            else "",
        )


if __name__ == "__main__":
    main()
