# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Follow rows that were already tiny in layer zero at 3072 with fp32 masters."""

import csv
import os
import sys
from pathlib import Path

import numpy as np
import tensorstore as ts
from levanter.tensorstore_serialization import ARRAY_DRIVER, KVSTORE_DRIVER, build_kvstore_spec
from rigging.filesystem.s3_compat import configure_coreweave_s3

configure_coreweave_s3()
ctx = ts.Context(
    {
        "cache_pool": {"total_bytes_limit": 2**29},
        "data_copy_concurrency": {"limit": 12},
        "s3_request_concurrency": {"limit": 48},
    }
)


def projection(run, step, p):
    root = f"{os.environ['RUN_ROOT']}/{run}/dev/checkpoints/step-{step}"
    spec = {
        "driver": ARRAY_DRIVER,
        "kvstore": {
            "driver": KVSTORE_DRIVER,
            "base": build_kvstore_spec(root),
            "path": f"master_params/stacked_blocks/stacked/mlp/expert_mlp/w_{p}",
        },
    }
    a = ts.open(spec, open=True, read=True, write=False, context=ctx).result()
    x = np.asarray(a[0].read().result())
    assert x.shape == (384, 256, 256) and x.dtype == np.float32
    return x if p == "down" else x.transpose(0, 2, 1)


def snapshot(run, step):
    x = np.stack([projection(run, step, p) for p in ["gate", "up", "down"]])
    n = np.linalg.norm(x, axis=-1)
    assert np.all(n > 0)
    return x, n


with (Path(os.environ["IRIS_OUTPUT_DIR"]) / "trajectory.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "run",
            "step",
            "cohort_at_3072",
            "projection",
            "rows",
            "experts",
            "min_ratio",
            "p05_ratio",
            "median_ratio",
            "p95_ratio",
            "max_ratio",
            "p05_cosine",
            "median_cosine",
            "strict_now",
        ]
    )
    for run in sys.argv[1:]:
        x, n = snapshot(run, 3072)
        for step in [4096, 5120]:
            y, m = snapshot(run, step)
            joint = np.linalg.norm(n, axis=0)
            strict = n.max(axis=0) < 0.01
            now = m.max(axis=0) < 0.01
            for label, subset in [("strict", strict), ("joint003", joint < 0.03), ("large", joint >= 0.5)]:
                if not subset.any():
                    continue
                for i, p in enumerate(["gate", "up", "down"]):
                    ratio = (m[i] / n[i])[subset]
                    cos = ((x[i] * y[i]).sum(-1) / (m[i] * n[i]))[subset]
                    writer.writerow(
                        [
                            run,
                            step,
                            label,
                            p,
                            subset.sum(),
                            subset.any(1).sum(),
                            *np.quantile(ratio, [0, 0.05, 0.5, 0.95, 1]),
                            *np.quantile(cos, [0.05, 0.5]),
                            (now & subset).sum(),
                        ]
                    )
            print(run, step, "strict retained", int((strict & now).sum()), "of", int(strict.sum()), flush=True)
            del y, m
        del x, n
