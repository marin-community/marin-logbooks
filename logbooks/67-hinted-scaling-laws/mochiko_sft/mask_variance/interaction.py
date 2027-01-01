# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""One nonnegative log-compute by hint interaction, tested at the same forecast cutoffs."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import (
    _JOINT_LOWER_BOUNDS,
    _JOINT_UPPER_BOUNDS,
    _best_least_squares,
    _joint_starts,
)
from scipy.special import expit

ROOT = Path(__file__).resolve().parent


def predict(task):
    family, scale, acc, n = task
    x = (scale - scale[0])[:, None]
    h = np.arange(11)[None, :] / 10

    def evaluate(theta):
        a, b, z, u, l, f, g = theta
        return np.maximum(f, l + (u - l) * expit(z + a * x + (b + g * x) * h))

    def residuals(theta):
        return (evaluate(theta)[:n] - acc[:n]).ravel()

    starts = [(*s, 0.0) for s in _joint_starts()]
    theta = _best_least_squares(residuals, starts, ((*_JOINT_LOWER_BOUNDS, 0.0), (*_JOINT_UPPER_BOUNDS, np.inf)))
    output = evaluate(theta)
    rows = []
    for j in range(n, len(x)):
        rows.append(
            dict(
                family=family,
                n=n,
                target=j + 1,
                forecast=output[j, 0],
                actual=acc[j, 0],
                slope=theta[0],
                hint=theta[1],
                interaction=theta[6],
                rmse=np.sqrt(np.mean(residuals(theta) ** 2)),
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
            tasks.append((family, data.index.to_numpy(), data.to_numpy(), n))
    with ProcessPoolExecutor(4) as pool:
        rows = pd.DataFrame([r for group in pool.map(predict, tasks) for r in group])
    base = pd.read_csv(ROOT / f"{prefix}bend-sweep.csv").query("alpha==0")
    result = rows.merge(
        base[["family", "n", "target", "largest", "forecast", "ae"]],
        on=["family", "n", "target"],
        suffixes=("", "_original"),
        validate="one_to_one",
    )
    result["new_ae"] = 100 * (result.forecast - result.actual).abs()
    result.to_csv(ROOT / f"{prefix}interaction.csv", index=False)
    primary = result.largest & ((result.family != "delphi") | (result.n >= 7))
    for tag, mask in [
        ("primary", primary),
        ("final", result.largest & (result.n + 1 == result.target)),
        ("intermediate", ~result.largest),
    ]:
        scores = result[mask].groupby("family")[["ae", "new_ae"]].mean()
        print(tag, scores.mean())
        if tag == "primary":
            print(scores.round(2))
    print(result[(result.family == "mochiko") & result.largest].round(4).to_string(index=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "")
