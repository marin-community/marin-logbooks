# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Subsample the original 16 completions to compare one archived mask with K new masks at equal cost."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from analyze import DRAWS, cells, fit, scored
from panel import HERE, NAMES, read


def tasks(table, old, budget):
    rng = np.random.default_rng(6716)
    for draw in range(DRAWS):
        order = np.argsort(rng.random(table.shape[1:]), axis=-1)[..., :budget]
        hints = np.take_along_axis(table, order[None], axis=-1).mean((2, 3))
        a = cells(old, hints, old[:5, -1])
        for n in range(2, 6):
            yield draw, 1, budget, n, a[:n]


def run(root, count):
    prefix = f"first{count}-"
    data = np.load(root / "masks" / f"{prefix}main.npz")
    ids = data["ids"]
    old = data["old"].mean(-1)
    table = np.empty((5, 9, len(ids), 16), dtype=np.uint8)
    expected = {(p, h): 16 if h else 32 for p in ids for h in range(11)}
    for m, model in enumerate(NAMES[:5]):
        paths = sorted((root / "sft/mochiko262").glob(model + ".*.csv"))
        bits = read(paths, model, expected, [])
        for j, problem in enumerate(ids):
            for h in range(1, 10):
                table[m, h - 1, j] = bits[problem, h]
    np.testing.assert_allclose(table.mean((2, 3)), old[:5, 1:-1])
    with ProcessPoolExecutor(4) as pool:
        samples = scored([r for group in pool.map(fit, tasks(table, old, 2 * count), chunksize=4) for r in group], old)
    samples.to_csv(HERE / f"{prefix}single-draws.csv.gz", index=False)
    summary = samples.groupby(["n", "target", "actual"]).agg(
        forecast=("forecast", "mean"),
        sd=("forecast", "std"),
        q05=("forecast", lambda x: x.quantile(0.05)),
        q95=("forecast", lambda x: x.quantile(0.95)),
        mae=("ae", "mean"),
    )
    summary.to_csv(HERE / f"{prefix}single.csv")
    print(summary.round(5))


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
