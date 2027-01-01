# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Change the information or capability coordinate, leaving the masking estimator fixed."""

import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from marin.scaling_laws.hinted_fit import fit_joint_law
from masks import matrix, solution
from panel import HERE, NAMES, C
from scipy.optimize import least_squares

H = np.arange(11) / 10


def load_words(root, ids, prefix):
    """Verify all per-problem measurements and align levels, masks and model sizes."""
    index = {p: i for i, p in enumerate(ids)}
    out = np.full((5, 2, len(ids), 11, 3), np.nan)
    out[:, :, :, 0] = 0
    hashes = []
    for m, name in enumerate(NAMES[:5]):
        path = root / f"{name}.json"
        hashes.append((path.name, hashlib.sha256(path.read_bytes()).hexdigest()))
        records = json.loads(path.read_bytes())
        assert len(records) == 12445
        for pid, level, panel, size, length, loss in records:
            assert panel in ("new", "old") and 1 <= level <= 10
            slot = out[m, int(panel == "new"), index[pid], level]
            assert np.isnan(slot).all() and min(size, length, loss) > 0
            slot[:] = [size, length, loss]
    assert np.isnan(out[:, 1, :, 10]).all()
    out[:, 1, :, 10] = out[:, 0, :, 10]
    assert np.isfinite(out).all() and (out[..., :2] == out[:1, ..., :2]).all()
    pd.DataFrame(hashes, columns=["file", "sha256"]).to_csv(HERE / f"{prefix}nll-hashes.csv", index=False)
    return out


def loss_forecast(scale, bpb, n):
    """Fit a nonnegative loss floor plus a power law. With two rungs fix the floor to zero."""
    ratio = 10 ** (scale - scale[0])
    train = bpb[:n]
    if n == 2:
        alpha = max(0, np.log(train[0] / train[1]) / np.log(ratio[1]))
        return train[0] * ratio ** (-alpha), alpha, 0

    def predict(params):
        floor, size, alpha = params
        return floor + size * ratio ** (-alpha)

    bounds = ([0, 0, 0], [np.inf, np.inf, 2])
    fits = [
        least_squares(lambda p: predict(p)[:n] - train, [0, train[0], a], bounds=bounds) for a in (0.025, 0.1, 0.3, 0.8)
    ]
    params = min(fits, key=lambda fit: fit.cost).x
    return predict(params), params[2], params[0]


def estimate(task):
    family, arm, method, fold, n, x, y, h, loss = task
    predicted_loss, alpha, floor = loss_forecast(x, loss, n)
    use_loss = method in ("loss", "oracle")
    if use_loss:
        assert loss[0] > loss[n - 1]
        unit = (x[n - 1] - x[0]) / (loss[0] - loss[n - 1])
        c = x[0] + (loss[0] - loss[:n]) * unit
    else:
        c = x[:n]
    fit = fit_joint_law(np.repeat(c, 11), h[:n].ravel(), y[:n].ravel())
    rows = []
    for j in range(n, len(x)):
        observed = loss[j] if j < len(loss) else np.nan
        value = observed if method == "oracle" else predicted_loss[j]
        if method == "oracle" and not np.isfinite(value):
            continue
        target = x[0] + (loss[0] - value) * unit if use_loss else x[j]
        pred = float(fit.predict(target, 0.0))
        rows.append(
            dict(
                family=family,
                arm=arm,
                method=method,
                fold=fold,
                n=n,
                target=j + 1,
                largest=j == len(x) - 1,
                forecast=pred,
                actual=y[j, 0],
                pred_bpb=predicted_loss[j],
                actual_bpb=observed,
                alpha=alpha,
                loss_floor=floor,
                exchange=fit.capability_slope / max(fit.hint_slope, 1e-10),
                rmse=np.sqrt(np.mean((fit.predict(c[:, None], h[:n]) - y[:n]) ** 2)),
            )
        )
    return rows


def tasks(root, delphi, prefix):
    data = np.load(root / "masks/main.npz")
    old = data["old"]
    multi = old.copy()
    multi[:-1, 1:-1] = data["table"].mean((-1, -2))
    new = old.copy()
    idx = np.arange(655)
    new[:-1, 1:-1] = np.take_along_axis(data["table"].mean(-1), (idx % 8)[None, None, :, None], axis=-1)[..., 0]
    words = load_words(root / "masks" / prefix.rstrip("-"), data["ids"], prefix)
    full = words[:, 0, :, 10]
    bpb = full[:, :, 2].sum(1) / full[:, :, 0].sum(1) / np.log(2)
    source = matrix((root / "requests.json.gz").read_bytes())
    lengths = np.array([len(solution(source[p, 10]).split()) for p in data["ids"]])
    # Equal inclusion probability for every word, even when their additive surprisal differs.
    inclusion = np.ceil(lengths[:, None] * H) / lengths[:, None]
    expected = (full[:, :, 2] @ inclusion) / len(lengths)
    measurements = []
    for arm, accuracy, k in [("archive", old, 0), ("sampled", new, 1), ("eight", multi, 1)]:
        totals = words[:, k].mean(1)
        for i, name in enumerate(NAMES[:5]):
            for j in range(11):
                size, tokens, nats = totals[i, j]
                measurements.append(
                    dict(
                        arm=arm,
                        model=name,
                        hint=H[j],
                        mean_bytes=size,
                        mean_tokens=tokens,
                        mean_nats=nats,
                        additive_nats=expected[i, j],
                        bpb=bpb[i],
                        accuracy=accuracy[i, j].mean(),
                    )
                )
        methods = {
            "mask": np.tile(H, (5, 1)),
            "tokens": totals[:, :, 1] / totals[0, -1, 1],
            "surprisal": totals[:, :, 2] / totals[0, -1, 2],
            "additive": expected / expected[0, -1],
            "relative": totals[:, :, 2] / totals[:, [-1], 2],
        }
        for n in range(2, 6):
            for name, h in methods.items():
                yield "mochiko", arm, name, -1, n, C, accuracy.mean(-1), h, bpb
    pd.DataFrame(measurements).to_csv(HERE / f"{prefix}information.csv", index=False)
    if prefix:
        return
    folds = np.random.default_rng(6719).permutation(len(idx)) % 5
    for fold in range(5):
        validation = full[:, folds == fold]
        loss = validation[:, :, 2].sum(1) / validation[:, :, 0].sum(1) / np.log(2)
        outcomes = multi[:, :, folds != fold].mean(-1)
        for n in range(2, 6):
            for name in ("mask", "loss", "oracle"):
                yield "mochiko", "crossfit", name, fold, n, C, outcomes, np.tile(H, (5, 1)), loss
    gsm = np.load(root / "irt/delphi.npz")
    ref = pd.read_csv(delphi).sort_values("train_flops")
    x = np.log10(ref.train_flops.to_numpy())
    indices = np.abs(gsm["x"][:, None] - x).argmin(0)
    np.testing.assert_allclose(gsm["x"][indices], x, atol=1e-6)
    scores = gsm["y"][indices, :11].mean(-1)
    for n in range(2, len(x)):
        for name in ("mask", "loss", "oracle"):
            yield "delphi", "matched", name, -1, n, x, scores, np.tile(H, (len(x), 1)), ref.bits_per_byte.to_numpy()


def main(root, delphi, prefix):
    with ProcessPoolExecutor(4) as pool:
        results = pd.DataFrame([r for group in pool.map(estimate, tasks(root, delphi, prefix)) for r in group])
    results.to_csv(HERE / f"{prefix}axis-fits.csv", index=False)
    scores = results.groupby(["family", "arm", "method", "n", "target", "largest"], as_index=False)[
        ["forecast", "actual"]
    ].mean()
    scores["ae_pp"] = (scores.forecast - scores.actual).abs() * 100
    scores.to_csv(HERE / f"{prefix}axis-scores.csv", index=False)
    print(
        scores[scores.largest]
        .pivot(index=["family", "arm", "method"], columns="n", values="forecast")
        .round(4)
        .to_string()
    )
    print(scores.groupby(["family", "arm", "method", "largest"]).ae_pp.mean().unstack().round(3))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "")
