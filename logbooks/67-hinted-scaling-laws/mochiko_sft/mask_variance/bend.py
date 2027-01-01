# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Transfer the curvature of the capability axis across held-out model families."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import fit_joint_law

ROOT = Path(__file__).resolve().parent
ALPHAS = [0, 0.025, 0.05, 0.10, 0.20, 0.40]


def predict(task):
    family, scale, acc, n, alpha = task
    anchor = scale[n - 1]
    b = alpha * np.log(10)
    x = scale if b == 0 else anchor - np.expm1(-b * (scale - anchor)) / b
    law = fit_joint_law(np.repeat(x[:n], 11), np.tile(np.arange(11) / 10, n), acc[:n].ravel())
    rows = []
    for j in range(n, len(x)):
        y = float(law.predict(x[j], 0))
        actual = acc[j, 0]
        rows.append(
            dict(
                family=family,
                n=n,
                target=j + 1,
                largest=j == len(x) - 1,
                alpha=alpha,
                forecast=y,
                actual=actual,
                ae=100 * abs(y - actual),
            )
        )
    return rows


def run(path, prefix):
    source = pd.read_csv(path)
    tasks = []
    for family, group in source[source.method == "masking"].groupby("family"):
        data = group.pivot(index="scale", columns="hint", values="accuracy")
        if family == "mochiko":
            data.iloc[:5, :] = pd.read_csv(ROOT / f"{prefix}surface.csv", index_col=0).values[:5]
        assert np.isfinite(data.values[:-1]).all()
        for n in range(2, len(data)):
            for alpha in ALPHAS:
                tasks.append((family, data.index.to_numpy(), data.to_numpy(), n, alpha))
    with ProcessPoolExecutor(4) as pool:
        full = pd.DataFrame([r for group in pool.map(predict, tasks) for r in group])
    full.to_csv(ROOT / f"{prefix}bend-sweep.csv", index=False)
    primary = full.largest & ((full.family != "delphi") | (full.n >= 7))
    losses = full[primary].groupby(["family", "alpha"]).ae.mean().unstack()
    print(losses.round(2))
    selected = []
    for family, group in full.groupby("family"):
        donors = losses.loc[losses.index.str.split("_").str[0] != family.split("_")[0]]
        chosen = donors.mean().idxmin()
        for tag, q in [
            ("primary", primary),
            ("final", full.largest & (full.n + 1 == full.target)),
            ("intermediate", ~full.largest),
        ]:
            d = group[q.loc[group.index]]
            baseline = d[d.alpha == 0]
            new = d[d.alpha == chosen]
            assert np.array_equal(baseline.target.values, new.target.values)
            selected.append(
                dict(
                    family=family,
                    split=tag,
                    alpha=chosen,
                    count=len(new),
                    original_mae=baseline.ae.mean(),
                    transfer_mae=new.ae.mean(),
                )
            )
    scores = pd.DataFrame(selected)
    scores.to_csv(ROOT / f"{prefix}bend.csv", index=False)
    print(scores[scores.split == "primary"].round(3))
    print(scores.groupby("split")[["original_mae", "transfer_mae"]].mean())
    print(full[(full.family == "mochiko") & (full.n == 5)])


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
