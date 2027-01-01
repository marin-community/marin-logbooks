# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Build a verified array for each arm. Reuse unchanged scores for paired redaction."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from masks import EXCLUDED, matrix, requests

HERE = Path(__file__).resolve().parent
METHOD = "masking"
CFG = json.loads((HERE / "five.json").read_text())
NAMES = [*CFG["labels"], CFG["target"]]
C = np.log10([CFG["flops"][m] for m in NAMES])


def read(paths, model, expected, log):
    seen = {}
    assert paths, model
    for path in paths:
        log.append(dict(file=path.name, rows=0, errors=0, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        with path.open() as stream:
            for row in csv.DictReader(stream):
                if row["method"] == "truncation":
                    continue
                key = (int(row["problem_id"]), round(10 * float(row["hint"])))
                if key[0] in EXCLUDED:
                    continue
                assert row["model"] == model and key in expected and key not in seen, (path, key)
                assert row["method"] == (METHOD if key[1] else "none")
                bits = row["passed"].strip()
                assert len(bits) == expected[key] and set(bits) <= set("01E")
                seen[key] = [int(c == "1") for c in bits]
                log[-1]["rows"] += 1
                log[-1]["errors"] += bits.count("E")
    assert seen.keys() == expected.keys(), (model, paths[0], len(seen), len(expected))
    return seen


def original(root, log):
    source = matrix((root / "requests.json.gz").read_bytes())
    ids = sorted({i for i, h in source})
    index = {p: i for i, p in enumerate(ids)}
    k = len(ids)
    old = np.empty((6, 11, k))
    for m, model in enumerate(NAMES):
        folder = root / ("mochi" if m == 5 else "sft/mochiko262")
        files = sorted(folder.glob(model + ".*.csv"))
        values = read(files, model, {(i, h): 16 if h else 32 for i in ids for h in range(11)}, log)
        for (pid, h), v in values.items():
            old[m, h, index[pid]] = np.mean(v)
    assert abs(old[-1, 0].mean() - 0.42204198473282445) < 1e-12
    return source, ids, index, old


def build(root, arm, count=8):
    log = []
    source, ids, index, old = original(root, log)
    k = len(ids)
    table = np.empty((5, 9, k, count, 2), dtype=np.uint8)
    endpoint = old[:-1, -1].copy()
    changes = np.zeros((9, 10, k), dtype=bool)
    for name in ["main", "redact"] if arm == "redact" else ["main"]:
        for rep in ([*range(count), 8] if name == "redact" else range(count)):
            batch = requests(source, rep, name)
            keys = {(int(r["problem_id"]), round(r["hint"] * 10)): r["n"] for r in batch}
            assert len(keys) == len(batch)
            if name == "main":
                assert len(keys) == 5895
            for m, model in enumerate(NAMES[:5]):
                files = sorted((root / "masks" / name).glob(f"{model}.m{rep}.*.csv"))
                if any(path.name.endswith(".base.csv") for path in files):
                    files = [path for path in files if not path.name.endswith(".p1.csv")]
                values = read(files, model, keys, log)
                for (pid, h), v in values.items():
                    if name == "redact":
                        changes[rep, h - 1, index[pid]] = True
                    if rep == 8:
                        endpoint[m, index[pid]] = np.mean(v)
                    else:
                        table[m, h - 1, index[pid], rep] = v
    if count < 8:
        arm = f"first{count}-{arm}"
    data = root / "masks" / f"{arm}.npz"
    np.savez_compressed(data, ids=ids, old=old, table=table, endpoint=endpoint, changes=changes)
    frame = pd.DataFrame(log)
    frame.to_csv(HERE / f"{arm}-checksums.csv", index=False)
    print(data, len(frame), int(frame.errors.sum()), table.mean((2, 3, 4)), flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
