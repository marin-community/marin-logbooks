# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Identify the raw optimizer step from consecutive fp32 masters and the known step radius.

For x' = (x-u)/b, ||u||/||x|| = lr. Solve the scalar quadratic for b. The two roots
correspond to raw steps with equal tangential components but different radial ones.
Use the direction from the saved buffers to pick a root, then test the reconstruction.
"""

import csv
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import tensorstore as ts
from levanter.optim.util import NEWTON_SCHULZ_COEFFICIENTS
from levanter.tensorstore_serialization import ARRAY_DRIVER, KVSTORE_DRIVER, build_kvstore_spec
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.heuristic import MoeHeuristic

STEP = int(os.environ.get("COHORT_STEP", "3072"))
MOM = "opt_state/inner_state/inner_states/muonh/inner_state/0/momentum_buffer"
AUTH = os.environ.get("PARAMS_KEY", "master_params")
CTX = ts.Context(
    {
        "cache_pool": {"total_bytes_limit": 2**29},
        "data_copy_concurrency": {"limit": 8},
        "s3_request_concurrency": {"limit": 32},
    }
)


def read(root, kind, proj, layer):
    path = f"{kind}/stacked_blocks/stacked/mlp/expert_mlp/w_{proj}"
    spec = {
        "driver": ARRAY_DRIVER,
        "kvstore": {"driver": KVSTORE_DRIVER, "base": build_kvstore_spec(root), "path": path},
    }
    a = ts.open(spec, open=True, read=True, write=False, context=CTX).result()
    v = np.asarray(a[layer].read().result())
    assert v.shape == (384, 256, 256) and v.dtype == np.float32 and np.isfinite(v).all(), (v.dtype, v.shape)
    return v


def inner(x, y):
    return np.einsum("ijk,ijk->", x, y, dtype=np.float64)


def norm(x):
    return np.sqrt(inner(x, x))


def ns(z, steps):
    # Approximate the BF16 QuACK operator in FP32. Keep the native orientation and coefficient cycle.
    a = NEWTON_SCHULZ_COEFFICIENTS["quintic"]
    v = z / (np.linalg.norm(z, axis=(-2, -1), keepdims=True) + 1e-8)
    for i in range(steps):
        alpha, beta, gamma = a[i % len(a)]
        g = v @ v.transpose(0, 2, 1)
        v = alpha * v + (beta * g + gamma * (g @ g)) @ v
    return v


def row_square(x, p):
    return np.square(x).sum(axis=2 if p == "down" else 1, dtype=np.float64)


def replay_step(run, roots, projection, layer):
    """Return gradient and proposed direction from the stored FP32 moments."""
    if run.startswith(("mr2-adam-", "mr2-adamh-", "ml5-adam-", "ml5-adamh-")):
        group = "relative_adamh" if "-adamh-" in run else "relative_adam"
        path = f"opt_state/inner_state/inner_states/{group}/inner_state/0"
        m0, m1 = [read(r, path + "/mu", projection, layer) for r in roots]
        g = (m1 - np.float32(0.9) * m0) / np.float32(0.1)
        del m0
        v = read(roots[1], path + "/nu", projection, layer)
        # Bias correction on the first moment is a common factor that cancels in relative-step scaling.
        sigma = np.sqrt(v / np.float32(1 - 0.999 ** (STEP + 1)))
        return g, m1, m1 / (sigma + np.float32(7.58440408037441e-16))

    m0, m1 = [read(r, MOM, projection, layer) for r in roots]
    g = m1 - np.float32(0.95) * m0
    z = np.float32(0.95) * m1 + g
    return g, z, ns(z, 10 if "ns10" in run else 5)


def analyze(run, layer, lr, details, table):
    roots = [f"{os.environ['RUN_ROOT']}/{run}/dev/checkpoints/step-{i}" for i in (STEP, STEP + 1)]
    for i, r in enumerate(roots):
        assert json.loads((StoragePath(r) / "metadata.json").read_text())["step"] == STEP + i
    all_sq = np.zeros((8, 384, 256), np.float64)
    for p in ["gate", "up", "down"]:
        x, y = [read(r, AUTH, p, layer) for r in roots]
        g, z, v = replay_step(run, roots, p, layer)
        xx, yy, xy = inner(x, x), inner(y, y), inner(x, y)
        v *= lr * np.sqrt(xx) / norm(v)
        if run.startswith(("mr2-muon-", "mr2-adam-", "ml5-muon-", "ml5-adam-")):
            # The stored step is the raw displacement when there is no final projection.
            b = 1.0
            error = [norm(x - y - v) / norm(v), None]
            other_scale = None
            idx = 0
        else:
            assert abs(yy / xx - 1) < 1e-5
            disc = (xy / yy) ** 2 - (1 - lr**2) * xx / yy
            assert disc > 0, disc
            choices = [xy / yy + np.sqrt(disc), xy / yy - np.sqrt(disc)]
            error = [norm(x - b * y - v) / norm(v) for b in choices]
            idx = int(np.argmin(error))
            b = choices[idx]
            other_scale = 1 / choices[1 - idx]
        raw = x - b * y
        ratio = norm(raw) / np.sqrt(xx)
        details.writerow(
            [run, layer, p, lr, np.sqrt(xx), norm(g), 1 / b, other_scale, error[idx], error[1 - idx], ratio]
        )
        print(run, layer, p, "grad", norm(g), "projection", 1 / b, "rel errors", error, flush=True)
        assert abs(ratio - lr) < 1e-6
        # Contribution to change of squared row norm, exactly additive through the projection.
        post_raw = row_square(b * y, p)
        before = row_square(x, p)
        after = row_square(y, p)
        for dst, a in zip(
            all_sq,
            [
                before,
                after,
                row_square(g, p),
                row_square(raw, p),
                post_raw - before,
                after - post_raw,
                row_square(z, p),
                row_square(v, p),
            ],
            strict=True,
        ):
            dst += a
        del x, y, z, g, v, raw
    r, t, grad, update, d_raw, d_proj, nest, replay = all_sq
    r, t, grad, update, nest, replay = map(np.sqrt, [r, t, grad, update, nest, replay])
    assert np.allclose(t * t - r * r, d_raw + d_proj, atol=1e-10)
    within = np.median(grad, axis=1, keepdims=True)
    rel_update = update / np.maximum(np.median(update, axis=1, keepdims=True), 1e-30)
    rel_grad = grad / np.maximum(within, 1e-30)
    final_step = 5120 if STEP == 3072 else 1792
    final = f"{os.environ['RUN_ROOT']}/{run}/dev/checkpoints/step-{final_step}"
    end_norm = np.sqrt(sum(row_square(read(final, AUTH, p, layer), p) for p in ["gate", "up", "down"]))
    thresholds = np.quantile(r, np.arange(1, 10) / 10)
    edges = [0.0, *thresholds, np.inf]
    for decile, (lower, upper) in enumerate(itertools.pairwise(edges), start=1):
        mask = (r >= lower) & (r < upper)
        if not mask.any():
            continue

        def med(v, mask=mask):
            return np.median(v[mask])

        table.writerow(
            [
                run,
                layer,
                lower,
                upper,
                mask.sum(),
                mask.any(1).sum(),
                med(r),
                med(grad),
                med(rel_grad),
                med(update),
                med(rel_update),
                med(replay),
                med(t / r - 1),
                med(d_raw / (r * r)),
                med(d_proj / (r * r)),
                med(d_raw / (r * r) + d_proj / (r * r)),
                np.mean(t[mask] < r[mask]),
                np.mean((t[mask] < r[mask]) & (d_raw[mask] >= 0)),
                decile,
                med(end_norm),
                med(end_norm / r),
            ]
        )


def recovery(out: Path, lr: float) -> None:
    """Follow the same initial units across the four continuation arms."""
    assert STEP == 5120
    with (out / "recovery.csv").open("w") as f:
        table = csv.writer(f)
        table.writerow(
            [
                "run",
                "layer",
                "cohort",
                "n",
                "initial",
                "grad",
                "raw_update",
                "after_one",
                "final",
                "retained",
                "final_over_initial",
                "shape_cosine",
            ]
        )
        for base in sys.argv[1:]:
            root = os.environ["RUN_ROOT"]
            start = f"{root}/{base}/dev/checkpoints/step-5120"
            for layer in (0, 12):
                orig = [read(start, AUTH, p, layer) for p in ("gate", "up", "down")]
                initial = np.sqrt(sum(row_square(x, p) for x, p in zip(orig, ("gate", "up", "down"), strict=True)))
                tag = np.arange(256) % 16
                eligible = (initial[:, ::2] >= 0.5) & (initial[:, 1::2] < 0.3)
                donors = np.zeros_like(initial, dtype=bool)
                donors[:, ::2] = eligible
                cohorts = {
                    "tenth": (initial >= 0.5) & (tag == 0),
                    "third": (initial >= 0.5) & (tag == 1),
                    "untouched": (initial >= 0.5) & (tag == 2),
                    "donor": donors,
                    "copy": np.roll(donors, 1, axis=-1),
                }
                for arm in ("control", "shrink", "floor", "split"):
                    run = base.replace("-base-", f"-{arm}-")
                    first = f"{root}/{run}/dev/checkpoints/step-5121"
                    end = f"{root}/{run}/dev/checkpoints/step-5420"
                    stats = np.zeros((4, 384, 256), np.float64)
                    corr = np.zeros_like(initial)
                    for x, p in zip(orig, ("gate", "up", "down"), strict=True):
                        if arm != "floor":
                            g, _, v = replay_step(run, [start, first], p, layer)
                            stats[0] += row_square(g, p)
                            # Recreate the FP32 step radius after the initial intervention.
                            y = x.copy() if p == "down" else x.swapaxes(1, 2).copy()
                            if arm == "split":
                                y[:, 1::2] = np.where(
                                    eligible[..., None], y[:, ::2] * (0.49 if p == "down" else 1.0), y[:, 1::2]
                                )
                                if p == "down":
                                    y[:, ::2] = np.where(eligible[..., None], 0.51 * y[:, ::2], y[:, ::2])
                            elif arm in ("shrink", "floor"):
                                y[:, tag == 0] *= 0.1
                                y[:, tag == 1] *= 0.3
                            stats[1] += row_square(v, p) * (lr * norm(y) / norm(v)) ** 2
                            stats[2] += row_square(read(first, AUTH, p, layer), p)
                        z = read(end, AUTH, p, layer)
                        stats[3] += row_square(z, p)
                        if p != "down":
                            rows = z.swapaxes(1, 2)
                            a, b = rows[:, ::2], rows[:, 1::2]
                            cosine = (a * b).sum(-1) / np.maximum(
                                np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-25
                            )
                            corr += 0.5 * np.repeat(cosine, 2, axis=-1)
                    grad, update, one, last = np.sqrt(stats)
                    for cohort, mask in cohorts.items():
                        if not mask.any():
                            continue
                        table.writerow(
                            [
                                run,
                                layer,
                                cohort,
                                mask.sum(),
                                np.median(initial[mask]),
                                *([np.median(a[mask]) for a in (grad, update, one)] if arm != "floor" else [""] * 3),
                                np.median(last[mask]),
                                np.mean(last[mask] >= 0.3),
                                np.median(last[mask] / initial[mask]),
                                np.median(corr[mask]) if cohort in ("donor", "copy") else "",
                            ]
                        )
                    f.flush()


def main():
    configure_coreweave_s3()
    out = Path(os.environ["IRIS_OUTPUT_DIR"])
    config = MoeHeuristic().build_optimizer_config(num_train_steps=6144, batch_size=32, hidden_dim=512, seq_len=4096)
    lr = float(os.environ.get("RATE", "1")) * float(config.lr_scheduler(12288)(STEP))
    if STEP == 5120:
        recovery(out, lr)
        return
    with (out / "banks.csv").open("w") as f, (out / "cohorts.csv").open("w") as h:
        details, table = csv.writer(f), csv.writer(h)
        details.writerow(
            [
                "run",
                "layer",
                "projection",
                "lr",
                "bank_norm",
                "grad_norm",
                "scale",
                "alt_scale",
                "relative_error",
                "alt_error",
                "inferred_lr",
            ]
        )
        table.writerow(
            [
                "run",
                "layer",
                "lo",
                "hi",
                "rows",
                "experts",
                "norm",
                "grad",
                "grad_vs_expert",
                "raw_step",
                "raw_vs_expert",
                "step_replay",
                "relative_change",
                "raw_delta_sq",
                "rescale_delta_sq",
                "total_delta_sq",
                "shrink_fraction",
                "projection_tipped_fraction",
                "decile",
                "final_median",
                "median_final_ratio",
            ]
        )
        for run in sys.argv[1:]:
            assert "per-" not in run
            for layer in ((0, 12) if run.startswith("mr2-") else (0, 1, 2, 12)):
                analyze(run, layer, lr, details, table)
                f.flush()
                h.flush()


if __name__ == "__main__":
    main()
