# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired, dropless held-out losses with a different routed branch disabled on each pass."""

import csv
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.cutlass_kernel_cache import cutlass_kernel_cache, install
from levanter.grug.sharding import compact_grug_mesh
from levanter.store.cache import TreeCache
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import _h100_ladder_model, _h100_ladder_rung
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.train import DEFAULT_DROPLESS_MOE_IMPLEMENTATION
from experiments.grug.moe_hero_ep.weights import restore_weights

configure_coreweave_s3()
B = 4
S = 1024
N = 32
DOMAINS = ["c4_en", "dolma_100_programing_languages"]


def docs(domain):
    path = f"{os.environ['PALOMA_ROOT']}/{domain}-llama3/2026.06.28/validation"
    cache = TreeCache.load(path, exemplar={"input_ids": np.array([1], dtype=np.int32)})
    rows = []
    for start in range(0, len(cache), 256):
        for row in cache.get_batch_sync(slice(start, min(len(cache), start + 256))):
            x = row["input_ids"]
            if len(x) >= S:
                rows.append(x[:S])
                if len(rows) == N:
                    return np.asarray(rows, np.int32)
    raise ValueError(f"Too few long documents in {domain}: {len(rows)}")


@eqx.filter_jit
def score(model, tokens):
    losses = model.next_token_loss(tokens, loss_weight=None, reduction="none", logsumexp_weight=None)
    return losses[:, :-1].mean(axis=-1)


def mlp(m):
    return m.stacked_blocks.stacked.mlp


def altered(model, arm):
    if arm == "base":
        return model
    if arm == "gain1":

        def select_gain(m):
            return mlp(m).latent_norm.weight

        g = select_gain(model)
        g0 = g[0].astype(jnp.float32)
        return eqx.tree_at(select_gain, model, g.at[0].set((g0 / jnp.sqrt(jnp.mean(g0**2))).astype(g.dtype)))

    def select(m):
        return mlp(m).w_latent_up

    p = select(model)
    layer = 0 if arm == "l0" else model.config.num_layers // 2
    return eqx.tree_at(select, model, p.at[layer].set(0))


def main():
    batches = {domain: docs(domain) for domain in DOMAINS}
    print("validation", [(k, v.shape) for k, v in batches.items()], flush=True)
    if sys.argv[1] == "data":
        return
    install(cutlass_kernel_cache())
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    assert jax.default_backend() == "gpu"
    policy = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")
    with jax.set_mesh(mesh), (Path(os.environ["IRIS_OUTPUT_DIR"]) / "ablation.csv").open("w") as f:
        table = csv.writer(f)
        table.writerow(["run", "step", "domain", "doc", "base", "l0", "middle", "gain1"])
        spec = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))
        for arg in sys.argv[1:]:
            run, depth, latent, window, steps = arg.split(":")
            cfg = replace(
                _h100_ladder_model(_h100_ladder_rung("d512")),
                num_layers=int(depth),
                latent_dim=int(latent),
                sliding_window=int(window),
                moe_implementation=DEFAULT_DROPLESS_MOE_IMPLEMENTATION,
                num_expert_waves=1,
            )
            for step in steps.split(","):
                root = f"{os.environ['RUN_ROOT']}/{run}/dev/checkpoints/step-{step}"
                metadata = json.loads((StoragePath(root) / "metadata.json").read_text())
                assert int(step) == metadata["step"]
                model = policy.cast_to_compute(restore_weights(root, digest(metadata), cfg, mesh))
                print("restored", run, step, flush=True)
                for domain, data in batches.items():
                    results = []
                    for arm in ["base", "l0", "middle", "gain1"]:
                        modified = altered(model, arm)
                        values = np.concatenate(
                            [np.asarray(score(modified, jax.device_put(x, spec))) for x in data.reshape(-1, B, S)]
                        )
                        assert np.isfinite(values).all()
                        results.append(values)
                    res = np.stack(results, axis=1)
                    table.writerows([run, step, domain, i, *v] for i, v in enumerate(res))
                    f.flush()
                    print(
                        run,
                        step,
                        domain,
                        "base",
                        float(res[:, 0].mean()),
                        "delta",
                        (res[:, 1:] - res[:, 0:1]).mean(0).tolist(),
                        flush=True,
                    )
                del model, modified


if __name__ == "__main__":
    main()
