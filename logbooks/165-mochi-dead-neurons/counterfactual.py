# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate within-expert gradient scaling and replay the same momentum for five or ten iterations."""

import csv
import os
import sys
from pathlib import Path

import numpy as np
import tensorstore as ts
from levanter.optim.util import NEWTON_SCHULZ_COEFFICIENTS
from levanter.tensorstore_serialization import ARRAY_DRIVER, KVSTORE_DRIVER, build_kvstore_spec
from rigging.filesystem.s3_compat import configure_coreweave_s3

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


def main():
    configure_coreweave_s3()
    with (Path(os.environ["IRIS_OUTPUT_DIR"]) / "replay.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "run",
                "projection",
                "lo",
                "hi",
                "rows",
                "grad_fraction",
                "ns5_fraction",
                "ns10_fraction",
                "ns10_over_ns5",
                "slope",
                "experts",
            ]
        )
        for run in sys.argv[1:]:
            roots = [f"{os.environ['RUN_ROOT']}/{run}/dev/checkpoints/step-{i}" for i in (STEP, STEP + 1)]
            norms = [row_square(read(roots[0], AUTH, p, 0), p) for p in ["gate", "up", "down"]]
            joint = np.sqrt(sum(norms))
            for p in ["gate", "up", "down"]:
                old, new = [read(r, MOM, p, 0) for r in roots]
                grad = new - np.float32(0.95) * old
                z = np.float32(0.95) * new + grad
                del old, new

                def nsrow(it, z=z, p=p):
                    m = ns(z, it)
                    return np.sqrt(row_square(m, p)) / norm(m)

                g = np.sqrt(row_square(grad, p))
                five, ten = nsrow(5), nsrow(10)
                # Estimate the within-expert log/log slope for the fading tail, using only
                # experts with at least 8 such neurons. No assumptions about token balance.
                xx = xy = 0.0
                experts = 0
                for i in range(joint.shape[0]):
                    keep = (joint[i] < 0.3) & (g[i] > 0)
                    if keep.sum() < 8:
                        continue
                    experts += 1
                    x = np.log(joint[i, keep])
                    y = np.log(g[i, keep])
                    xx += np.sum((x - x.mean()) ** 2)
                    xy += np.sum((x - x.mean()) * (y - y.mean()))
                for lo, hi in [(0, 0.03), (0.03, 0.1), (0.1, 0.2), (0.2, 0.3), (0.5, 100)]:
                    mask = (joint >= lo) & (joint < hi)
                    live = joint >= 0.5

                    def relative(v, mask=mask, live=live):
                        return np.median(v[mask]) / np.median(v[live])

                    w.writerow(
                        [
                            run,
                            p,
                            lo,
                            hi,
                            mask.sum(),
                            relative(g),
                            relative(five),
                            relative(ten),
                            np.median(ten[mask] / np.maximum(five[mask], 1e-30)),
                            xy / xx,
                            experts,
                        ]
                    )
                print(run, p, "slope", xy / xx, "experts", experts, flush=True)
                f.flush()


if __name__ == "__main__":
    main()
