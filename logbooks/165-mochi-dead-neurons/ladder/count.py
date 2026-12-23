"""Read native expert banks in chunk-aligned blocks. Return only per-expert counts and per-layer statistics."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import tensorstore as ts
from levanter.tensorstore_serialization import build_kvstore_spec
from rigging.filesystem.s3_compat import configure_coreweave_s3

configure_coreweave_s3()
ctx = ts.Context(
    {
        "cache_pool": {"total_bytes_limit": 2**29},
        "data_copy_concurrency": {"limit": 12},
        "s3_request_concurrency": {"limit": 48},
    }
)
out = Path(os.environ["IRIS_OUTPUT_DIR"])
out.mkdir(parents=True, exist_ok=True)
name = sys.argv[1]
old = name == "old"
L, E, B = (22, 384, 2) if old else (32, 512, 16)
run = "rav-ladder-d2048-v3/2026.08.18" if old else "mvb-d2048-1-mochi"
key = "master_params" if old else "params"
prev = None
for step in [3000, 6000, 9000, 12000, 15000] if old else [16136, 32272]:
    root = f"s3://marin-us-east-02a/marin/grug/{run}/checkpoints/step-{step}"

    def array(leaf, root=root):
        return ts.open(
            {
                "driver": "zarr3",
                "kvstore": {
                    "driver": "ocdbt",
                    "base": build_kvstore_spec(root),
                    "path": key + "/stacked_blocks/stacked/mlp/" + leaf,
                },
            },
            open=True,
            read=True,
            write=False,
            context=ctx,
        ).result()

    gain = array("latent_norm/weight").read().result().astype(np.float32)
    assert gain.shape == (L, 1024)
    gain = np.sqrt(np.square(gain).mean(1))
    banks = [array("expert_mlp/w_" + p) for p in ("gate", "up", "down")]
    assert all(a.shape == (L, E, 1024, 1024) for a in banks)
    print("GAINS", step, gain.tolist(), flush=True)
    masks = np.empty((2, L, E, 1024), bool)
    rows = []
    for start in range(0, L, B):
        sums = np.empty((3, B, E, 1024), np.float32)
        for i, a in enumerate(banks):
            for j in range(0, E, 64):
                x = a[start : start + B, j : j + 64].read().result()
                assert x.dtype == np.float32
                x = x.astype("bfloat16").astype(np.float32)
                np.square(x, out=x)
                sums[i, :, j : j + 64] = x.sum(axis=-1 if i == 2 else -2, dtype=np.float64)
                del x
        assert np.isfinite(sums).all()
        joint = np.sqrt(sums.sum(0))
        masks[0, start : start + B] = joint < 0.3
        masks[1, start : start + B] = sums.max(0) < 0.0001
        for k in range(B):
            l = start + k
            dead, strict = masks[:, l]
            row = dict(
                step=step,
                layer=l,
                gain=float(gain[l]),
                count=E * 1024,
                below=int(dead.sum()),
                strict=int(strict.sum()),
                experts=int(dead.any(1).sum()),
                maximum=int(dead.sum(1).max()),
                median=float(np.median(joint[k])),
                persist=int((prev[0, l] & dead).sum()) if prev is not None else None,
            )
            rows.append(row)
            print("LADDER_NORM", json.dumps(row), flush=True)
    result = dict(run=run, step=step, rows=rows, counts=masks.sum(3).tolist())
    (out / f"{name}-{step}.json").write_text(json.dumps(result))
    prev = masks
print("LADDER_DONE", name, flush=True)
