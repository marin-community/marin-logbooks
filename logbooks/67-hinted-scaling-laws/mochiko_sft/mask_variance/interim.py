# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Report a separate interim comparison using only complete, matched mask replicates."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from analyze import cells, fit, scored
from panel import HERE, NAMES, original, read, requests


def snapshot(folder, model, rep, size):
    """Take the earliest locally captured full CSV, ignoring partial and later attempts."""
    path = folder / f"{model}.m{rep}.p1.csv"
    for f in sorted(path.glob("*"), key=lambda x: x.stat().st_birthtime):
        if f.read_bytes().count(b"\n") == size + 1:
            return f
    raise FileNotFoundError(path)


def interim(root, reps, arm):
    log = []
    source, ids, index, old = original(root, log)
    table = np.zeros((5, 9, len(ids), len(reps), 2), dtype=np.uint8)
    folder = root / "masks/snapshots/main"
    for r, rep in enumerate(reps):
        batch = requests(source, rep, "main")
        keys = {(int(row["problem_id"]), round(row["hint"] * 10)): 2 for row in batch}
        assert len(keys) == 5895
        for m, model in enumerate(NAMES[:5]):
            path = snapshot(folder, model, rep, len(keys))
            values = read([path], model, keys, log)
            log[-1]["file"] = path.parent.name
            for (pid, h), v in values.items():
                table[m, h - 1, index[pid], r] = v
    end = old[:5, -1].copy()
    for rep in ([*reps, 8] if arm == "redact" else []):
        batch = requests(source, rep, "redact")
        keys = {(int(row["problem_id"]), round(row["hint"] * 10)): row["n"] for row in batch}
        for m, model in enumerate(NAMES[:5]):
            path = root / "masks/redact" / f"{model}.m{rep}.p1.csv"
            values = read([path], model, keys, log)
            log[-1]["file"] = "redact/" + path.name
            for (pid, h), v in values.items():
                if rep == 8:
                    end[m, index[pid]] = np.mean(v)
                else:
                    table[m, h - 1, index[pid], reps.index(rep)] = v
    np.savez_compressed(root / "masks" / f"interim-{arm}.npz", table=table, old=old, endpoint=end, reps=reps)
    table = table.mean(-1)
    old = old.mean(-1)
    rows = []
    with ProcessPoolExecutor(4) as pool:
        for k in range(1, len(reps) + 1):
            data = cells(old, table[..., :k].mean((2, 3)), end.mean(1))
            for group in pool.map(fit, [(k, k, 2, n, data[:n]) for n in range(2, 6)]):
                rows.extend(group)
    result = scored(rows, old)
    result["replicates"] = result.masks.map(lambda k: ",".join(map(str, reps[:k])))
    result.to_csv(HERE / f"interim-{arm}.csv", index=False)
    pd.DataFrame(log).to_csv(HERE / f"interim-{arm}-checksums.csv", index=False)
    print(result[result.target == "Mochi"][["replicates", "n", "forecast", "error"]])


if __name__ == "__main__":
    for name in ["main", "redact"]:
        interim(Path(sys.argv[1]), [int(v) for v in sys.argv[2:]], name)
