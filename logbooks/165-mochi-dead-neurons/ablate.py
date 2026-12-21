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
from experiments.grug.moe_hero_ep.model import (
    AttentionMask,
    _apply_rotary_embedding_fused,
    _embedding_gather,
    _flatten_tokens,
    _router_top_k,
    _token_spec,
    rms_norm,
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
def score(model, tokens):
    losses = model.next_token_loss(tokens, loss_weight=None, reduction="none", logsumexp_weight=None)
    return losses[:, :-1].mean(axis=-1)


@eqx.filter_jit
def attention_stats(model, tokens):
    """Reconstruct local head probabilities and actual gates on the one-KV-head d512 proxy."""
    layer = model.stacked_blocks.get_layer(0)
    cfg = model.config
    a = layer.attn
    assert cfg.rope_fused and cfg.stored_kv_heads == 1 and cfg.sliding_window >= tokens.shape[1]
    hidden = model.embed_gated_norm(model.embed_norm(_embedding_gather(model.token_embed, tokens)))
    x = layer.attn_gated_norm(layer.rms_attn(hidden))
    q = jnp.einsum("bsh,hd->bsd", x, a.w_q)
    k = jnp.einsum("bsh,hd->bsd", x, a.w_k)
    if a.sconv_k is not None:
        k = a.sconv_k(k, None)
    h = cfg.inferred_head_dim
    q = rms_norm(q.reshape((*tokens.shape, cfg.num_heads, h)))
    k = rms_norm(k.reshape((*tokens.shape, 1, h)))
    q, k = _apply_rotary_embedding_fused(
        q, k, seq_len=tokens.shape[1], head_dim=h, rotary_dim=h // 2, rope=cfg.rope, disable_rope=False
    )
    logits = jnp.einsum("bshd,btd->bsht", (q * cfg.qk_mult).astype(jnp.float32), k[:, :, 0].astype(jnp.float32))
    positions = jnp.arange(tokens.shape[1])
    distance = positions[:, None] - positions[None, :]
    probabilities = jax.nn.softmax(jnp.where(distance[:, None, :] >= 0, logits / h**0.5, -jnp.inf), axis=-1)
    local = jnp.sum(probabilities * (distance[:, None, :] < 16), axis=-1)
    gate = 2 * jax.nn.sigmoid(jnp.einsum("bsd,dn->bsn", x, a.attn_gate))
    return local.mean(axis=1), gate.astype(jnp.float32).mean(axis=1)


@eqx.filter_jit
def layer_zero(model, tokens):
    """Measure the RMS after the learned latent scales on actual layer-zero inputs."""
    layer = model.stacked_blocks.get_layer(0)
    hidden = model.embed_gated_norm(model.embed_norm(_embedding_gather(model.token_embed, tokens)))
    x = layer.attn_gated_norm(layer.rms_attn(hidden))
    attn = layer.attn(x, AttentionMask.causal(), disable_rope=jnp.array(False), is_global=jnp.array(False))
    if layer.sconv_attn is not None:
        attn = layer.sconv_attn(attn, None)
    x = _flatten_tokens(layer.mlp_gated_norm(layer.rms_mlp(hidden + attn)))
    z = layer.mlp.latent_norm(jnp.einsum("td,dl->tl", x, layer.mlp.w_latent_down, out_sharding=_token_spec()))
    rms = jnp.sqrt(jnp.mean(z.astype(jnp.float32).reshape((*tokens.shape, -1)) ** 2, axis=(1, 2)))
    logits = jnp.einsum("td,de->te", x, layer.mlp.router, out_sharding=_token_spec()).astype(jnp.float32)
    k = model.config.num_experts_per_token
    routes = _router_top_k(logits + layer.mlp.router_bias, k + 1)[:, :k]
    plain = _router_top_k(logits, k + 1)[:, :k]
    overlap = (routes[:, :, None] == plain[:, None, :]).any(axis=-1)
    return rms, routes.reshape((*tokens.shape, k)), overlap.reshape((*tokens.shape, k)).mean(axis=(1, 2))


def repeat_overlap(tokens, routes):
    """Fraction of routes shared with the previous occurrence of this token in the excerpt."""
    order = np.argsort(tokens, kind="stable")
    same = tokens[order[1:]] == tokens[order[:-1]]
    prev, cur = routes[order[:-1][same]], routes[order[1:][same]]
    return (cur[:, :, None] == prev[:, None, :]).any(axis=-1).mean() if len(cur) else float("nan")


def mlp(m):
    return m.stacked_blocks.stacked.mlp


def altered(model, arm):
    if arm == "base":
        return model

    if arm in ("shared", "both_paths"):

        def select_shared(m):
            return tuple(expert.w_down for expert in m.stacked_blocks.stacked.shared)

        model = eqx.tree_at(select_shared, model, tuple(w.at[:3].set(0) for w in select_shared(model)))
        if arm == "shared":
            return model
        arm = "early"

    def select(m):
        return mlp(m).w_latent_up

    p = select(model)
    middle = model.config.num_layers // 2
    layer = {
        "l0": 0,
        "l1": 1,
        "l2": 2,
        "early": slice(3),
        "middle": middle,
        "middle3": slice(middle, middle + 3),
    }[arm]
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
        arms = ["base", "early", "l0", "l1", "l2", "middle", "middle3", "shared", "both_paths"]
        heads = [f"{key}{i}" for key in ("mass", "gate") for i in range(4)]
        table.writerow(
            ["run", "step", "domain", "doc", *arms, *heads, "input_rms", "unbiased_overlap", "repeat_overlap"]
        )
        spec = NamedSharding(mesh, P(("replica_dcn", "data", "expert"), None))
        for arg in sys.argv[1:]:
            run, depth, latent, window, steps = arg.split(":")
            cfg = replace(
                _h100_ladder_model(_h100_ladder_rung("d512")),
                num_layers=int(depth),
                half_bias_layers=3 if "-bias-" in run else 0,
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
                    blocks = [jax.device_put(x, spec) for x in data.reshape(-1, B, S)]
                    diagnostics = []
                    for block in blocks:
                        mass, gate = attention_stats(model, block)
                        rms, routes, overlap = layer_zero(model, block)
                        repeat = [
                            repeat_overlap(t, r) for t, r in zip(np.asarray(block), np.asarray(routes), strict=True)
                        ]
                        diagnostics.append(np.column_stack((mass, gate, rms, overlap, repeat)))
                    stats = np.concatenate(diagnostics)
                    assert stats.shape == (N, 11) and np.isfinite(stats).all()
                    for arm in arms:
                        modified = altered(model, arm)
                        values = np.concatenate([np.asarray(score(modified, x)) for x in blocks])
                        assert np.isfinite(values).all()
                        results.append(values)
                    res = np.stack(results, axis=1)
                    table.writerows([run, step, domain, i, *v, *stats[i]] for i, v in enumerate(res))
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
