# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure routed, shared and joint prefixes and isolated triples in a single BF16 weight pass."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.cutlass_kernel_cache import cutlass_kernel_cache, install
from levanter.grug.sharding import compact_grug_mesh
from levanter.utils.jax_utils import leaf_key_paths
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep import model as m
from experiments.grug.moe_hero_ep.train import DEFAULT_DROPLESS_MOE_IMPLEMENTATION, _proxy_documents

ROOT = "s3://marin-us-east-02a/marin"
EXPORT = ROOT + "/exports/mochi/step-393491/468c3103dd-cpu-20261110-schema3-a1"
BLOCK = "stacked_blocks/stacked/"


def names(spec, experts):
    if ".mlp.experts." in spec.name:
        return [spec.name.replace(".experts.", f".experts.{i}.") for i in range(experts)]
    return [spec.name]


def read_layer(fs, root, index, specs, experts, pool):
    """Read BF16 tensors by range in export order, without holding whole shard files."""
    dest = {}
    lookup = {}
    for spec in specs:
        for i, key in enumerate(names(spec, experts)):
            lookup[key] = (spec, i)
    paths = sorted({index[key] for key in lookup})

    def header(path):
        uri = root + "/" + path
        raw = fs.cat_file(uri, start=0, end=65536)
        start = int.from_bytes(raw[:8], "little") + 8
        assert 8 < start <= len(raw)
        return path, (uri, start, json.loads(raw[8:start]))

    headers = dict(pool.map(header, paths))
    chunks = []
    for key, (spec, i) in lookup.items():
        uri, start, meta = headers[index[key]]
        item = meta[key]
        dims = tuple(item["shape"])
        assert item["dtype"] == "BF16", key
        bank = ".mlp.experts." in spec.name
        if i == 0:
            dest[spec.path] = np.empty((experts, *dims) if bank else dims, dtype=jnp.bfloat16)
        array = dest[spec.path][i] if bank else dest[spec.path]
        assert array.shape == dims
        a, b = item["data_offsets"]
        assert b - a == array.nbytes
        buf = array.view(np.uint8).reshape(-1)
        for offset in range(0, b - a, 64 << 20):
            span = buf[offset : offset + (64 << 20)]
            chunks.append((uri, start + a + offset, span))

    def fill(chunk):
        path, offset, buf = chunk
        payload = fs.cat_file(path, start=offset, end=offset + buf.size)
        assert len(payload) == buf.size
        buf[:] = np.frombuffer(payload, np.uint8)

    list(pool.map(fill, chunks))
    return dest


def materialize(template, data, specs, mesh, prefix):
    """Undo the exporter layout and verify all shapes against the Grug model."""
    paths = [prefix + p.replace(".", "/") for p in jax.tree.leaves(leaf_key_paths(template))]
    leaves, tree = jax.tree.flatten(template)
    assert set(paths) == set(data), set(paths) ^ set(data)
    layout = {s.path: s.layout for s in specs}
    arrays = []
    for path, shape in zip(paths, leaves, strict=True):
        array = jax.device_put(data.pop(path), NamedSharding(mesh, P()))
        if layout[path] == m.InferenceWeightLayout.LINEAR:
            array = jnp.swapaxes(array, -1, -2)
        assert array.shape == shape.shape, (path, array.shape, shape.shape)
        arrays.append(array)
    return jax.tree.unflatten(tree, arrays)


@eqx.filter_jit
def embed(model, tokens):
    return model.embed_gated_norm(model.embed_norm(m._embedding_gather(model.token_embed, tokens)))


@eqx.filter_jit
def apply_layer(block, x, global_layer, mute_routed, mute_shared):
    cfg = block.mlp.cfg
    # The entire evaluation sequence fits within the local window. Both attention masks are causal.
    assert x.shape[1] <= cfg.sliding_window
    mask = m.AttentionMask(is_causal=True)
    lower, valid = m.fa4_cute_segment_bounds(mask, batch_size=x.shape[0], seq_len=x.shape[1], sliding_window=None)
    spec = P(m._BATCH_AXES, None)
    lower = jax.sharding.reshard(lower, spec)
    valid = jax.sharding.reshard(valid, spec)
    scale = m._global_query_scale(cfg, lower, valid)
    up = block.mlp.w_latent_up
    block = eqx.tree_at(lambda b: b.mlp.w_latent_up, block, jnp.where(mute_routed, 0, up))

    def shared_projections(b):
        return tuple(expert.w_down for expert in b.shared)

    block = eqx.tree_at(
        shared_projections, block, tuple(jnp.where(mute_shared, 0, w) for w in shared_projections(block))
    )
    return block(x, mask.with_fa4_bounds(lower, valid), global_layer, global_layer, scale)[0]


@eqx.filter_jit
def score(model, x, tokens):
    hidden = model.final_gated_norm(model.final_norm(x))
    labels = jnp.pad(tokens[:, 1:], ((0, 0), (0, 1))).astype(jnp.int32)
    ce = m.fused_linear_softmax_cross_entropy_loss(
        hidden,
        model.output_proj,
        labels,
        weight=None,
        reduction="none",
        logsumexp_weight=None,
        dtype=jnp.float32,
        implementation="xla_fast_bwd",
        block_sizes=m._CE_BLOCK_SIZES,
    )
    return ce[:, :-1].mean(axis=1)


PATHS = ("routed", "shared", "both")
INTACT = ("intact", 0, 0)


def advance(block, states, index, mesh):
    """Branch from intact for new triples and extend each path's longest prefix once."""
    cfg = block.mlp.cfg

    def flag(v):
        return jax.device_put(np.array(v, dtype=np.bool_), NamedSharding(mesh, P()))

    global_layer = flag((index + 1) % cfg.global_every == 0 or index == cfg.num_layers - 1)
    no, yes = flag(False), flag(True)
    mute = {"routed": (yes, no), "shared": (no, yes), "both": (yes, yes)}
    intact = states[INTACT]
    # Replace each existing state as soon as it is consumed to bound peak memory.
    longest = {path: states[path, 0, index] if index else intact for path in PATHS}
    for key, x in states.items():
        path, start, end = key
        flags = mute[path] if start <= index < end else (no, no)
        states[key] = apply_layer(block, x, global_layer, *flags)
    for path in PATHS:
        states[path, 0, index + 1] = apply_layer(block, longest[path], global_layer, *mute[path])
        # Triple zero is identical to prefix three.
        if 0 < index <= cfg.num_layers - 3:
            states[path, index, index + 3] = apply_layer(block, intact, global_layer, *mute[path])
    return states


def main():
    configure_coreweave_s3()
    install(cutlass_kernel_cache())
    fs, root = filesystem_for(EXPORT)
    cfg = replace(
        m.GrugModelConfig.from_hf_config(m.GrugMoeHfConfig(**json.loads(fs.cat_file(root + "/config.json")))),
        attention_implementation="gpu_fa4_cute",
        moe_implementation=DEFAULT_DROPLESS_MOE_IMPLEMENTATION,
        expert_chunks=1,
        num_expert_waves=1,
    )
    assert (cfg.num_layers, cfg.num_experts, cfg.latent_dim, cfg.global_every) == (48, 384, 3072, 4)
    index = json.loads(fs.cat_file(root + "/model.safetensors.index.json"))["weight_map"]
    specs = m.grugmoe_inference_weight_specs(cfg)
    assert {k for spec in specs for k in names(spec, cfg.num_experts)} == set(index)
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    assert jax.default_backend() == "gpu" and jax.device_count() == 4
    docs = _proxy_documents(ROOT).reshape(2, 64, 1024)[:, :32].reshape(64, 1024)
    started = time.monotonic()
    with jax.set_mesh(mesh), ThreadPoolExecutor(24) as pool, ThreadPoolExecutor(1) as ahead:
        templ = eqx.filter_eval_shape(lambda: m.Transformer.init(cfg, key=jax.random.key(0)))
        outer = eqx.tree_at(lambda x: x.stacked_blocks, templ, None)
        block = eqx.filter_eval_shape(lambda: m.Block.init(cfg, key=jax.random.key(0)))

        def load(i):
            return read_layer(fs, root, index, [s for s in specs if s.layer_index == i], cfg.num_experts, pool)

        model = materialize(outer, load(None), specs, mesh, "")
        tokens = jax.device_put(docs, NamedSharding(mesh, P(m._BATCH_AXES, None)))
        states = {INTACT: embed(model, tokens)}
        pending = ahead.submit(load, 0)
        for i in range(cfg.num_layers):
            data = pending.result()
            if i + 1 < cfg.num_layers:
                pending = ahead.submit(load, i + 1)
            layer = materialize(block, data, specs, mesh, BLOCK)
            states = advance(layer, states, i, mesh)
            jax.block_until_ready(states)
            del layer
            print(f"FULL_LAYER {i} elapsed {time.monotonic()-started:.1f}", flush=True)
        assert len(states) == 1 + len(PATHS) * (2 * cfg.num_layers - 3)
        for key, x in states.items():
            loss = np.asarray(score(model, x, tokens))
            assert loss.shape == (64,) and np.isfinite(loss).all() and (loss > 0).all()
            print("FULL_PATH " + json.dumps([*key, loss.tolist()]), flush=True)
        print(f"FULL_DONE {len(states)} masks in {time.monotonic()-started:.1f}", flush=True)


if __name__ == "__main__":
    main()
