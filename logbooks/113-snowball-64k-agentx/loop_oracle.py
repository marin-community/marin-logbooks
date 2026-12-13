"""Teacher-forced, cache-free full-scan control for the three long Snowball parity prompts."""

import argparse
import dataclasses
import gc
import json
import time
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np
from jax.sharding import PartitionSpec as P, reshard
from levanter.grug.grug_moe import PreparedMoERouteCapture
from levanter.compat.hf_checkpoints import HFCheckpointConverter
from levanter.models.snowball import _BATCH_AXES, _activation_spec, is_long_attention_layer
from levanter.trainer import TrainerConfig
from levanter.utils.mesh import MeshConfig

from cohort_makespan import freeze_turns

TARGETS = {43447: [10267, 757, 4305, 279], 53882: [51210, 264, 55909, 1493], 58795: [40, 3358, 4305, 279]}
ROWS = 59392
TILE = 128


def attention(q, k, v, window):
    """Compute causal attention in FP32 over one complete sequence, tiling query rows."""
    def local(q, k, v):
        n, _, heads, d = q.shape
        groups = heads // k.shape[2]
        q = q.reshape(n, k.shape[2], groups, d)
        k, v = k[:, 0].astype(jnp.float32), v[:, 0].astype(jnp.float32)
        width = k.shape[0] if window is None else min(window + TILE - 1, k.shape[0])

        def tile(i, result):
            start = i * TILE
            begin = 0 if window is None else jnp.clip(jax.lax.axis_index("expert") * n + start - window + 1, 0, k.shape[0] - width)
            pos = jax.lax.axis_index("expert") * n + start + jnp.arange(TILE)
            keys = jax.lax.dynamic_slice_in_dim(k, begin, width)
            values = jax.lax.dynamic_slice_in_dim(v, begin, width)
            query = jax.lax.dynamic_slice_in_dim(q, start, TILE).astype(jnp.float32)
            logits = jnp.einsum("thgd,shd->hgts", query, keys) * d**-0.5
            distance = pos[:, None] - (begin + jnp.arange(width))
            mask = distance >= 0
            if window is not None:
                mask &= distance < window
            probs = jax.nn.softmax(jnp.where(mask, logits, -jnp.inf), axis=-1)
            out = jnp.einsum("hgts,shd->thgd", probs, values).astype(q.dtype)
            return jax.lax.dynamic_update_slice_in_dim(result, out, start, axis=0)
        return jax.lax.fori_loop(0, n // TILE, tile, jnp.zeros_like(q)).reshape(n, 1, heads, d)

    rows = P(_BATCH_AXES)
    return jax.shard_map(local, in_specs=(rows, P(), P()), out_specs=rows, check_vma=False)(
        reshard(q, rows), reshard(k, P()), reshard(v, P())
    )


@partial(jax.jit, static_argnames=("loop", "dtype"))
def score(model, ids, length, forced=None, *, loop, dtype):
    tf = model.transformer
    positions = jnp.arange(ids.size)
    token_valid = positions < length + 3
    tokens = reshard(ids[:, None], P(_BATCH_AXES))
    x = tf.token_embed.at[tokens].get(out_sharding=_activation_spec()).astype(dtype)

    def promote(obj):
        return jax.tree.map(lambda a: a.astype(jnp.float32) if dtype == jnp.float32 and eqx.is_inexact_array(a) else a, obj)

    x = promote(tf.embed_gated_norm)(promote(tf.embed_norm)(x))

    def step(x, block, full, layer):
        block = promote(block)
        experts = dataclasses.replace(block.mlp.expert_mlp, implementation="ring", capacity_factor=8.0)
        block = eqx.tree_at(lambda b: b.mlp.expert_mlp, block, experts)
        a = block.attn_gated_norm(block.rms_attn(x))

        def attend(is_full):
            q, k, v = block.attn._project_qkv(a, disable_rope=is_full, position_ids=positions[:, None])
            y = attention(q, k, v, None if is_full else model.config.sliding_window)
            return block.attn._project_output(a, y, v)

        y = attend(full) if isinstance(full, bool) else jax.lax.cond(full, lambda: attend(True), lambda: attend(False))
        x = x + y
        a = block.mlp_gated_norm(block.rms_mlp(x))
        capture = None
        if forced is not None:
            # Only expert IDs are replayed. Each arm recomputes combine weights. QB is unused here.
            capture = PreparedMoERouteCapture(selected_experts=forced[layer].astype(jnp.int32),
                                               token_valid=token_valid,
                                               qb_alpha=jnp.zeros((ids.size, 1), jnp.float32))
        routed = block.mlp._forward(a, True, token_valid, expert_implementation="separate", route_capture=capture)
        x = x + (routed.output + block.shared(a, replicated_token=False))
        return x, routed.routes[:, 0].astype(jnp.uint8)

    blocks = tf.blocks
    if loop == "scan":
        flags = jnp.array([is_long_attention_layer(i, 26) for i in range(26)])
        x, routes = jax.lax.scan(lambda x, args: step(x, *args), x, (blocks[0], flags, jnp.arange(26)))
    else:
        chunks = []
        if loop == "group":
            def group(x, data):
                index, layers = data
                rs = []
                for i, layer in enumerate(layers):
                    x, ids = step(x, layer, i == 3, 4 * index + i)
                    rs.append(ids)
                return x, jnp.stack(rs)
            x, rs = jax.lax.scan(group, x, (jnp.arange(6), blocks[:4]))
            chunks.append(rs.reshape(24, *rs.shape[2:]))
            blocks = blocks[4:]
        for i, block in enumerate(blocks, 26 - len(blocks)):
            x, rs = step(x, block, is_long_attention_layer(i, 26), i)
            chunks.append(rs[None])
        routes = jnp.concatenate(chunks)
    x = promote(tf.final_gated_norm)(promote(tf.final_norm)(x))
    x = x[:, 0].at[length - 1 + jnp.arange(4)].get(out_sharding=P())
    logits = jnp.einsum("pd,dv->pv", x, tf.output_proj.astype(dtype), out_sharding=P())
    return jax.nn.log_softmax(logits.astype(jnp.float32)), routes


def run(args):
    warm, _ = freeze_turns(args.bundle, 1, "h100-makespan-1-warmup")
    longest = {}
    for turn in warm:
        if turn.root not in longest or len(turn.prompt) > len(longest[turn.root].prompt):
            longest[turn.root] = turn
    prompts = {len(t.prompt): t.prompt for t in sorted(longest.values(), key=lambda t: len(t.prompt))[::3]}
    assert prompts.keys() == TARGETS.keys()
    trainer = TrainerConfig(mp=jmp.get_policy("p=bf16,c=bf16"),
        mesh=MeshConfig(axes={"replica": 1, "data": 1, "model": 1, "expert": 8, "context": 1}),
        use_explicit_mesh_axes=True)
    assert len(jax.devices()) == 8 and "H100" in jax.devices()[0].device_kind
    converter = HFCheckpointConverter.from_hf(args.weights)
    cfg = converter.default_config
    assert cfg.num_layers == 26 and cfg.num_experts <= 256
    ref = {}
    with trainer.use_device_mesh(), jax.default_matmul_precision("highest"):
        model = converter.load_pretrained(cfg.model_type, ref=args.weights, config=cfg,
                dtype=jnp.bfloat16, axis_mapping=trainer.parameter_axis_mapping)
        jax.block_until_ready(model)
        print("CHECKPOINT_READY", flush=True)
        for arm in ("reference", "scan", "group", "unroll"):
            loop = "scan" if arm == "reference" else arm
            variant = dataclasses.replace(model, _config=dataclasses.replace(cfg, inference_compact_loop=loop))
            variant = variant.prepare_compact_weights()
            for dtype in (jnp.float32, jnp.bfloat16):
                for n, prompt in prompts.items():
                    ids = jnp.asarray(list(prompt) + TARGETS[n][:-1] + [0] * (ROWS - n - 3), jnp.int32)
                    start = time.monotonic()
                    key = (dtype, n)
                    forced = None if arm == "reference" else jnp.asarray(ref[key][1])
                    dist, routes = jax.device_get(score(variant, ids, jnp.int32(n), forced, loop=loop, dtype=dtype))
                    assert np.isfinite(dist).all()
                    selected = dist[np.arange(4), TARGETS[n]]
                    if arm == "reference":
                        ref[key] = (selected, routes)
                    baseline, original = ref[key]
                    np.testing.assert_array_equal(routes, original)
                    changed = np.any(routes != original, axis=-1)
                    print("SCORE", json.dumps(dict(loop=arm, dtype=dtype.__name__, length=n,
                          logprobs=selected.tolist(), max_abs=float(np.max(np.abs(selected - baseline))),
                          changed_routes=int(changed.sum()), first_layer=int(np.argmax(changed.any(axis=1))) if changed.any() else None,
                          elapsed=time.monotonic()-start)), flush=True)
            del variant
            gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    run(parser.parse_args())
