# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure layer-zero SwiGLU activity on held-out routed tokens."""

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
from experiments.grug.moe_hero_ep.model import (
    _BATCH_AXES,
    AttentionMask,
    _embedding_gather,
    _flatten_tokens,
    _router_top_k,
    _seq_axis,
    _token_spec,
    fa4_cute_segment_bounds,
    get_abstract_mesh,
    reshard,
)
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
def features(model, tokens):
    # Layer zero always uses the local window. Compare the actual route histogram with the native forward.
    layer = model.stacked_blocks.get_layer(0)
    cfg = model.config
    hidden = model.embed_gated_norm(model.embed_norm(_embedding_gather(model.token_embed, tokens)))
    mask = AttentionMask(is_causal=True, sliding_window=cfg.sliding_window)
    bounds, valid = fa4_cute_segment_bounds(
        mask, batch_size=tokens.shape[0], seq_len=tokens.shape[1], sliding_window=cfg.sliding_window
    )
    spec = P(_BATCH_AXES, _seq_axis(get_abstract_mesh()))
    mask = AttentionMask.causal().with_fa4_bounds(reshard(bounds, spec), reshard(valid, spec))
    attn = layer.attn(
        layer.attn_gated_norm(layer.rms_attn(hidden)), mask, disable_rope=jnp.array(False), is_global=jnp.array(False)
    )
    if layer.sconv_attn is not None:
        attn = layer.sconv_attn(attn, None)
    x = _flatten_tokens(layer.mlp_gated_norm(layer.rms_mlp(hidden + attn)))
    module = layer.mlp
    logits = jnp.einsum("td,de->te", x, reshard(module.router, P(None, None))).astype(jnp.float32)
    ids = _router_top_k(logits + module.router_bias, 9)[:, :8]
    unbiased = _router_top_k(logits, 9)[:, :8]
    inputs = module.latent_norm(jnp.einsum("td,dl->tl", x, module.w_latent_down, out_sharding=_token_spec()))
    _, stats = model(tokens)
    return inputs.astype(jnp.float32), ids, unbiased, stats["routing_counts_per_layer"]


def analyze(model, spec, batches, run, step, writer):
    block = model.stacked_blocks.get_layer(0)
    gate, up, down = [
        np.asarray(v, dtype=np.float32)
        for v in (block.mlp.expert_mlp.w_gate, block.mlp.expert_mlp.w_up, block.mlp.expert_mlp.w_down)
    ]
    joint = np.sqrt((gate * gate + up * up).sum(axis=1) + (down * down).sum(axis=2))
    strict = (
        (np.linalg.norm(gate, axis=1) < 0.01)
        & (np.linalg.norm(up, axis=1) < 0.01)
        & (np.linalg.norm(down, axis=2) < 0.01)
    )
    for domain, data in batches.items():
        parts = [jax.tree.map(np.asarray, features(model, jax.device_put(x, spec))) for x in data.reshape(-1, B, S)]
        z, idx, unbiased, counts = [np.concatenate(x) for x in zip(*parts, strict=True)]
        n = np.bincount(idx.ravel(), minlength=384)
        native = counts.reshape(len(parts), -1, 384)[:, 0].sum(axis=0)
        discrepancy = np.abs(native - n).sum() / n.sum()
        print(run, step, domain, "routing mismatch", discrepancy, "min load", n.min(), flush=True)
        assert discrepancy < 0.001
        overlap = (idx[:, :, None] == unbiased[:, None, :]).any(-1).mean()
        rms = np.full_like(joint, np.nan)
        peak = np.full_like(joint, np.nan)
        # Replay only the selected inputs. Inputs and weights have the model's BF16 rounding,
        # then we accumulate the diagnostic SiLU product in float32.
        for e in range(384):
            if not n[e]:
                continue
            rows = z[np.where(idx == e)[0]]
            a = rows @ gate[e]
            h = (a / (1 + np.exp(-np.clip(a, -80, 80)))) * (rows @ up[e])
            rms[e] = np.sqrt(np.mean(h * h, axis=0))
            peak[e] = np.max(np.abs(h), axis=0)
        valid = (n[:, None] >= 32) & np.isfinite(rms)
        relative = rms / np.maximum(np.median(rms, axis=1, keepdims=True), 1e-30)
        relpeak = peak / np.maximum(np.median(peak, axis=1, keepdims=True), 1e-30)
        for low, high in [(0, 0.03), (0.03, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 100), (-1, 0)]:
            mask = (valid & strict) if low == -1 else valid & (joint >= low) & (joint < high)
            if not mask.any():
                continue
            typical = valid & (joint >= 0.5)
            between = np.median(rms[mask]) / np.median(rms[typical])
            writer.writerow(
                [
                    run,
                    step,
                    domain,
                    n.min(),
                    np.median(n),
                    (n < 32).sum(),
                    overlap,
                    discrepancy,
                    low,
                    high,
                    mask.sum(),
                    np.median(rms[mask]),
                    np.median(relative[mask]),
                    np.quantile(relative[mask], 0.9),
                    np.median(relpeak[mask]),
                    (relative[mask] < 0.05).mean(),
                    np.sqrt(np.mean(z * z)),
                    between,
                    (rms[mask] < 0.05 * np.median(rms[typical])).mean(),
                ]
            )


def run_probe():
    batches = {domain: docs(domain) for domain in DOMAINS}
    install(cutlass_kernel_cache())
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    assert jax.default_backend() == "gpu"
    policy = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16")
    with jax.set_mesh(mesh), (Path(os.environ["IRIS_OUTPUT_DIR"]) / "activity.csv").open("w") as f:
        table = csv.writer(f)
        table.writerow(
            [
                "run",
                "step",
                "domain",
                "min_load",
                "median_load",
                "under32",
                "overlap",
                "discrepancy",
                "lo",
                "hi",
                "rows",
                "rms",
                "relative_rms",
                "p90_relative",
                "relative_max",
                "below5pct",
                "latent_input_rms",
                "relative_to_large",
                "below5pct_large",
            ]
        )
        spec = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))
        for arg in sys.argv[1:]:
            run, depth, steps = arg.split(":")
            cfg = replace(
                _h100_ladder_model(_h100_ladder_rung("d512")),
                num_layers=int(depth),
                moe_implementation=DEFAULT_DROPLESS_MOE_IMPLEMENTATION,
                num_expert_waves=1,
            )
            for step in steps.split(","):
                root = f"{os.environ['RUN_ROOT']}/{run}/dev/checkpoints/step-{step}"
                metadata = json.loads((StoragePath(root) / "metadata.json").read_text())
                assert int(step) == metadata["step"]
                model = policy.cast_to_compute(restore_weights(root, digest(metadata), cfg, mesh))
                analyze(model, spec, batches, run, step, table)
                f.flush()
                del model


if __name__ == "__main__":
    run_probe()
