# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Test two latent problem classes using only smaller-model response profiles."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import fit_joint_law
from scipy.special import softmax, xlogy

ROOT = Path(__file__).resolve().parent


def membership(y, trials):
    """Two binomial profiles with Jeffreys smoothing, initialized on average difficulty."""
    a = y.reshape(-1, y.shape[-1]).T
    w = np.broadcast_to(trials, y.shape[:2]).ravel()
    sort = np.argsort(a.mean(1))
    prob = np.full(a.shape[0], 0.05)
    prob[sort[len(sort) // 2 :]] = 0.95
    q = np.column_stack([1 - prob, prob])
    for _ in range(500):
        rates = ((q.T @ a) * w + 0.5) / (q.sum(0)[:, None] * w + 1)
        likelihood = (a * w) @ np.log(rates.T) + ((1 - a) * w) @ np.log1p(-rates.T)
        updated = softmax(likelihood + np.log(q.mean(0) + 1e-12), axis=1)
        if np.abs(updated - q).max() < 1e-7:
            return updated
        q = updated
    raise RuntimeError("Mixture did not converge")


def fit(task):
    name, scale, y, trials, n = task
    q = membership(y[:n], trials)
    groups = [np.ones((len(q), 1)), q]
    rows = []
    for weights in groups:
        profiles = np.einsum("mhp,pk->kmh", y[:n], weights / weights.sum(0))
        laws = [fit_joint_law(np.repeat(scale[:n], 11), np.tile(np.arange(11) / 10, n), a.ravel()) for a in profiles]
        for j in range(n, len(scale)):
            means = np.array([float(law.predict(scale[j], 0)) for law in laws])
            p = weights @ means
            truth = y[j, 0]
            pred = p.mean()
            p = np.clip(p, 1e-8, 1 - 1e-8)
            rows.append(
                dict(
                    family=name,
                    n=n,
                    target=j + 1,
                    largest=j == len(scale) - 1,
                    classes=len(laws),
                    actual=truth.mean(),
                    forecast=pred,
                    mae=100 * abs(pred - truth.mean()),
                    nll=-np.mean(xlogy(truth, p) + xlogy(1 - truth, 1 - p)),
                    fraction=weights[:, 0].mean(),
                    class1=means[0],
                    class2=means[-1],
                )
            )
    return rows


def main(root, inputs):
    source = pd.read_csv(inputs)
    tasks = []
    for name, g in source.query("method=='masking'").groupby("family"):
        data = np.load(root / "irt" / f"{name}.npz")
        scale, y, trials = data["x"], data["y"][:, :11], data["n"][:11]
        raw = g.pivot(index="scale", columns="hint", values="accuracy").values
        np.testing.assert_allclose(y.mean(-1), raw, atol=1e-6)
        if name == "mochiko":
            a = np.load(root / "masks/main.npz")
            y = a["old"].copy()
            y[:5, 1:10] = a["table"].mean((-1, -2))
        for n in range(2, len(scale)):
            tasks.append((name, scale, y, trials, n))
    with ProcessPoolExecutor(4) as pool:
        rows = pd.DataFrame([r for group in pool.map(fit, tasks) for r in group])
    rows.to_csv(ROOT / "mixture.csv", index=False)
    for label, mask in [
        ("primary", rows.largest & ((rows.family != "delphi") | (rows.n >= 7))),
        ("last", rows.largest & (rows.n + 1 == rows.target)),
        ("intermediate", ~rows.largest),
    ]:
        scores = rows[mask].groupby(["family", "classes"])[["mae", "nll"]].mean().unstack()
        print(label, scores.mean())
        if label == "primary":
            print(scores.round(4))
    print(rows.query("family=='mochiko' and largest").round(4).to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
