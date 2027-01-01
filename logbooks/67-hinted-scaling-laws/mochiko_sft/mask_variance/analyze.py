# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Compare paired mask subsets at fixed and increasing decode budgets."""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import fit_joint_law
from panel import CFG, HERE, C, original

LABELS = [*CFG["labels"].values(), "Mochi"]
DRAWS = 128


def fit(task):
    """Fit only smaller models, then predict every subsequent model without hints."""
    draw, masks, decodes, n, a = task
    c = np.r_[np.repeat(C[:n], 10), C[:n]]
    h = np.r_[np.tile(np.arange(1, 11) / 10, n), np.zeros(n)]
    acc = np.r_[a[:n, 1:].ravel(), a[:n, 0]]
    law = fit_joint_law(c, h, acc)
    meta = dict(draw=draw, masks=masks, decodes=decodes, through=LABELS[n - 1], n=n, **asdict(law))
    meta["rmse"] = np.mean((law.predict(c, h) - acc) ** 2) ** 0.5
    return [dict(**meta, target=name, forecast=y) for name, y in zip(LABELS[n:], law.predict(C[n:], 0.0), strict=True)]


def cells(old, hints, endpoint):
    return np.column_stack((old[:5, 0], hints, endpoint))


def counts(size, decodes):
    if decodes == 1:
        return [n for n in [2, 4, 8] if n <= size]
    return [n for n in [1, 2, 4] if n < size]


def subsets(table, old, endpoint):
    """Draw shared permutations, nested within draw, independently by problem and level."""
    rng = np.random.default_rng(6701)
    pairs = table.mean(-1)
    for draw in range(DRAWS):
        order = np.argsort(rng.random(pairs.shape[1:]), axis=-1)
        bit = rng.integers(2, size=pairs.shape[1:])
        single = np.take_along_axis(table, bit[None, ..., None], axis=-1)[..., 0]
        for decodes, values in [(1, single), (2, pairs)]:
            ordered = np.take_along_axis(values, order[None], axis=-1).mean(2).cumsum(-1)
            for k in counts(table.shape[3], decodes):
                a = cells(old, ordered[..., k - 1] / k, endpoint)
                for n in range(2, 6):
                    yield draw, k, decodes, n, a[:n]


def components(table, old, endpoint, arm):
    """Decompose cell mean variation with problems fixed. All variances use unit accuracy."""
    pairs = table.mean(-1)
    pair_noise = (table[..., 0] != table[..., 1]).mean((2, 3)) / 4
    between = pairs.var(-1, ddof=1).mean(2) - pair_noise
    a = cells(old, pairs.mean((2, 3)), endpoint)
    rows = []
    for i, name in enumerate(LABELS[:5]):
        for j in range(11):
            row = dict(model=name, hint=j / 10, archive=old[i, j], accuracy=a[i, j])
            if 0 < j < 10:
                v, b = pair_noise[i, j - 1], between[i, j - 1]
                # A noisy moment estimate can be negative. Leave undefined standard errors blank.
                se = np.sqrt((b + v / 8) / 655) if b + v / 8 >= 0 else np.nan
                row.update(mask_var=b, pair_noise=v, se_1x16=se, se_8x2=np.sqrt((b + v) / 5240))
            rows.append(row)
    pd.DataFrame(rows).to_csv(HERE / f"{arm}-cells.csv", index=False)
    return a


def scored(rows, old):
    frame = pd.DataFrame(rows)
    frame["actual"] = frame.target.map(dict(zip(LABELS, old[:, 0], strict=True)))
    frame["error"] = frame.forecast - frame.actual
    frame["ae"] = frame.error.abs()
    return frame


def analyze(root, arm):
    if arm == "archive":
        old = original(root, [])[3].mean(-1)
        a = old[:5]
        k, d = 1, 16
    else:
        data = np.load(root / "masks" / f"{arm}.npz")
        old = data["old"].mean(-1)
        endpoint = data["endpoint"].mean(1)
        table = data["table"]
        a = components(table, old, endpoint, arm)
        k, d = table.shape[3], 2
    with ProcessPoolExecutor(4) as pool:
        point = [r for group in pool.map(fit, [(-1, k, d, n, a[:n]) for n in range(2, 6)]) for r in group]
        frame = scored(point, old)
        frame.to_csv(HERE / f"{arm}-point.csv", index=False)
        print(frame[["through", "target", "forecast", "actual", "error"]], flush=True)
        if arm == "archive":
            np.testing.assert_allclose(
                frame.forecast.iloc[[3, 6, 8, 9]], [0.140845522, 0.150511044, 0.433124279, 0.545418920], atol=0.00001
            )
            return
        total = 4 * DRAWS * (len(counts(k, 1)) + len(counts(k, 2)))
        rows = point.copy()
        for i, group in enumerate(pool.map(fit, subsets(table, old, endpoint), chunksize=4), 1):
            rows.extend(group)
            if i % 96 == 0:
                print(arm, i, "/", total, flush=True)
    samples = scored(rows, old)
    samples.to_csv(HERE / f"{arm}-draws.csv.gz", index=False)
    summary = samples.groupby(["n", "target", "masks", "decodes", "actual"]).agg(
        draws=("draw", "size"),
        forecast=("forecast", "mean"),
        sd=("forecast", "std"),
        q05=("forecast", lambda x: x.quantile(0.05)),
        q95=("forecast", lambda x: x.quantile(0.95)),
        bias=("error", "mean"),
        mae=("ae", "mean"),
    )
    summary.to_csv(HERE / f"{arm}-summary.csv")


if __name__ == "__main__":
    analyze(Path(sys.argv[1]), sys.argv[2])
