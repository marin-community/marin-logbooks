# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tensorstore as ts
from levanter.tensorstore_serialization import ARRAY_DRIVER, KVSTORE_DRIVER, build_kvstore_spec
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

configure_coreweave_s3()
ctx = ts.Context(
    {
        "cache_pool": {"total_bytes_limit": 2**29},
        "data_copy_concurrency": {"limit": 12},
        "s3_request_concurrency": {"limit": 48},
    }
)
out = Path(os.environ["IRIS_OUTPUT_DIR"])
out.mkdir(exist_ok=True, parents=True)


def array(root, name):
    spec = {
        "driver": ARRAY_DRIVER,
        "kvstore": {
            "driver": KVSTORE_DRIVER,
            "base": build_kvstore_spec(root),
            "path": "params/stacked_blocks/stacked/mlp/" + name,
        },
    }
    return ts.open(spec, open=True, read=True, write=False, context=ctx).result()


for arg in sys.argv[1:]:
    run, steps = arg.split(":")
    prev = None
    old_strict = None
    first_strict = None
    with (out / (run + ".csv")).open("w") as f:
        table = csv.writer(f)
        table.writerow(
            [
                "step",
                "layer",
                "neurons",
                "joint03",
                "strict001",
                "gain_rms",
                "persistent03",
                "expert_max03",
                "experts_affected",
                "median_norm",
                "p01",
                "p10",
                "p90",
                "gain_abs_mean",
                "persistent_strict",
                "first_strict_retained",
                "rms_norm",
                "p10_over_rms",
                "relative_small",
                "bank_gate",
                "bank_up",
                "bank_down",
            ]
        )
        for step in map(int, steps.split(",")):
            root = f"{os.environ['RUN_ROOT']}/{run}/dev/checkpoints/step-{step}"
            for _ in range(31):
                if (StoragePath(root) / "metadata.json").exists():
                    break
                time.sleep(5)
            assert json.loads((StoragePath(root) / "metadata.json").read_text())["step"] == step
            gain = np.asarray(array(root, "latent_norm/weight").read().result(), dtype=np.float32)
            L, latent = gain.shape
            _, experts, inp, w = array(root, "expert_mlp/w_gate").shape
            assert inp == latent
            norms = np.zeros((3, L, experts, w), dtype=np.float32)
            for i, name in enumerate(["gate", "up", "down"]):
                a = array(root, "expert_mlp/w_" + name)
                assert tuple(a.shape) == (
                    (L, experts, w, latent) if name == "down" else (L, experts, latent, w)
                ), a.shape
                span = max(1, a.chunk_layout.read_chunk.shape[0])
                for start in range(0, L, span):
                    x = np.asarray(a[start : start + span].read().result(), dtype=np.float32)
                    norms[i, start : start + span] = np.square(x).sum(
                        axis=-1 if name == "down" else -2, dtype=np.float64
                    )
                    del x
            assert np.isfinite(norms).all() and np.isfinite(gain).all()
            joint = np.sqrt(norms.sum(axis=0))
            dead = joint < 0.3
            strict = norms.max(axis=0) < 0.0001
            if step == int(os.environ.get("COHORT_STEP", "3072")):
                first_strict = strict.copy()
            for l in range(L):
                per = dead[l].sum(axis=1)
                rms = np.sqrt(np.mean(joint[l] ** 2, dtype=np.float64))
                table.writerow(
                    [
                        step,
                        l,
                        dead[l].size,
                        dead[l].sum(),
                        strict[l].sum(),
                        float(np.sqrt(np.mean(gain[l] ** 2))),
                        (prev[l] & dead[l]).sum() if prev is not None else "",
                        per.max(),
                        (per > 0).sum(),
                        float(np.median(joint[l])),
                        *np.quantile(joint[l], [0.01, 0.1, 0.9]),
                        np.abs(gain[l]).mean(),
                        (strict[l] & old_strict[l]).sum() if old_strict is not None else "",
                        (strict[l] & first_strict[l]).sum() if first_strict is not None else "",
                        rms,
                        np.quantile(joint[l], 0.1) / rms,
                        np.mean(joint[l] < 0.1 * rms),
                        *np.sqrt(norms[:, l].sum(axis=(1, 2), dtype=np.float64)),
                    ]
                )
            print(
                run,
                step,
                "joint03",
                dead.sum(axis=(1, 2)).tolist(),
                "gain",
                np.round(np.sqrt((gain**2).mean(axis=1)), 3).tolist(),
                flush=True,
            )
            prev = dead
            old_strict = strict
            f.flush()
