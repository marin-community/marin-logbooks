# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure routed, shared and joint prefixes and isolated triples in a single BF16 weight pass."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import tensorstore as ts
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.cutlass_kernel_cache import cutlass_kernel_cache, install
from levanter.grug.sharding import compact_grug_mesh
from levanter.tensorstore_serialization import build_kvstore_spec
from levanter.utils.jax_utils import leaf_key_paths
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep import model as m
from experiments.grug.moe_hero_ep.small_scale_abl_launch import SMALL_SHAPES, _small_model
from experiments.grug.moe_hero_ep.train import DEFAULT_DROPLESS_MOE_IMPLEMENTATION, _proxy_documents

ROOT = "s3://marin-us-east-02a/marin"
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
        assert 8 < start < 4_000_000
        if start > len(raw):
            raw = fs.cat_file(uri, start=0, end=start)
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
        if layout.get(path) == m.InferenceWeightLayout.LINEAR:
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
    cfg = block.mlp.cfg

    def flag(x):
        return jax.device_put(np.asarray(x, dtype=bool), NamedSharding(mesh, P()))

    global_layer = flag((index + 1) % cfg.global_every == 0 or index == cfg.num_layers - 1)
    no, yes = flag(False), flag(True)
    mute = {"routed": (yes, no), "shared": (no, yes), "both": (yes, yes)}
    intact = states[INTACT]
    middle = cfg.num_layers // 2
    for path in PATHS:
        if index == 0:
            for j in range(1, 10):
                states[path, 0, j] = intact
        if index in (1, middle):
            states[path, index, index + (1 if index == 1 else 3)] = intact
    cache = {}
    for key, x in states.items():
        path, start, end = key
        flags = mute[path] if start <= index < end else (no, no)
        tag = (id(x), id(flags[0]), id(flags[1]))
        if tag not in cache:
            cache[tag] = apply_layer(block, x, global_layer, *flags)
        states[key] = cache[tag]
    return states


def native_source(name, step, impl):
    old = name == "old"
    path = "rav-ladder-d2048-v3/2026.08.18" if old else "mvb-d2048-1-mochi"
    root = f"{ROOT}/grug/{path}/checkpoints/step-{step}"
    key = "master_params" if old else "params"
    cfg = _small_model(SMALL_SHAPES["d2048"], 1.15, "gpu_fa4_cute", impl, 1, 4096, 384 if old else 512, 8, None, None)
    cfg = replace(cfg, num_layers=22 if old else 32, capacity_factor=None)
    fs, p = filesystem_for(root)
    manifest = json.loads(fs.cat_file(p + "/manifest.json"))
    meta = {row["path"][len(key) + 1 :]: row for row in manifest["arrays"] if row["path"].startswith(key + "/")}
    ctx = ts.Context(
        {
            "cache_pool": {"total_bytes_limit": 2**29},
            "data_copy_concurrency": {"limit": 16},
            "s3_request_concurrency": {"limit": 64},
        }
    )

    def array(path):
        return ts.open(
            {"driver": "zarr3", "kvstore": {"driver": "ocdbt", "base": build_kvstore_spec(root), "path": path}},
            open=True,
            read=True,
            write=False,
            context=ctx,
        ).result()

    pending = array("pending_qb_betas").read().result()
    assert pending.shape == (cfg.num_layers, cfg.num_experts)
    bias = -pending + pending.mean(axis=-1, keepdims=True)
    ordinary = {}
    banks = {}
    for leaf, info in meta.items():
        a = array(key + "/" + leaf)
        assert list(a.shape) == info["shape"]
        if "expert_mlp/" in leaf:
            banks[leaf] = a.astype(ts.bfloat16)
        elif leaf.endswith("/router_bias"):
            ordinary[leaf] = bias.astype(jnp.bfloat16)
        else:
            ordinary[leaf] = a.astype(ts.bfloat16).read().result()
    assert len(banks) == 3
    group = meta[next(iter(banks))]["chunk_shape"][0]
    print("NATIVE", root, group, flush=True)
    bank_data = {}

    def load(index):
        if index is None:
            return {k: v for k, v in ordinary.items() if not k.startswith(BLOCK)}
        if index % group == 0:
            bank_data.clear()
            for k, a in banks.items():
                bank_data[k] = a[index : index + group].read().result()
        result = {k: v[index] for k, v in ordinary.items() if k.startswith(BLOCK)}
        result.update({k: v[index % group] for k, v in bank_data.items()})
        return result

    return cfg, load, []


def exported_source(step, impl, pool):
    tag = {6000: "c2d77ff288-cpu-a1", 12000: "67657d4b93-cpu-r3"}[step]
    fs, root = filesystem_for(f"{ROOT}/exports/mochi/step-{step}/{tag}")
    cfg = replace(
        m.GrugModelConfig.from_hf_config(m.GrugMoeHfConfig(**json.loads(fs.cat_file(root + "/config.json")))),
        attention_implementation="gpu_fa4_cute",
        moe_implementation=impl,
        expert_chunks=1,
        num_expert_waves=1,
    )
    assert (cfg.num_layers, cfg.num_experts, cfg.latent_dim, cfg.global_every) == (48, 384, 3072, 4)
    index = json.loads(fs.cat_file(root + "/model.safetensors.index.json"))["weight_map"]
    specs = m.grugmoe_inference_weight_specs(cfg)
    assert {k for spec in specs for k in names(spec, cfg.num_experts)} == set(index)

    def load(i):
        return read_layer(fs, root, index, [s for s in specs if s.layer_index == i], cfg.num_experts, pool)

    return cfg, load, specs


def count_full(data, pool, step, i):
    # HF expert banks use [E, neuron, latent] for gate/up and [E, latent, neuron] for down.
    def squares(k):
        def compute(a):
            x = a.astype(np.float32)
            return np.square(x, out=x).sum(axis=0 if k == "down" else 1, dtype=np.float64)

        return np.stack(list(pool.map(compute, data[BLOCK + "mlp/expert_mlp/w_" + k])))

    sums = np.stack([squares(k) for k in ("gate", "up", "down")])
    assert sums.shape == (3, 384, 3072) and np.isfinite(sums).all()
    joint = np.sqrt(sums.sum(0))
    dead = joint < 0.3
    strict = sums.max(0) < 0.0001
    gain = data[BLOCK + "mlp/latent_norm/weight"].astype(np.float32)
    ids = np.random.default_rng(8435).integers(0, 64, size=(48, 6))[i] + np.arange(6) * 64
    row = dict(
        step=step,
        layer=i,
        gain=float(np.sqrt((gain**2).mean())),
        count=int(dead.size),
        below=int(dead.sum()),
        strict=int(strict.sum()),
        experts=int(dead.any(1).sum()),
        median=float(np.median(joint)),
        maximum=int(dead.sum(1).max()),
        sample=int(dead[ids].sum()),
    )
    print("FULL_NORM", json.dumps(row), flush=True)


def run(name, step, docs, mesh, impl):
    started = time.monotonic()
    print("START", name, step, impl, flush=True)
    with jax.set_mesh(mesh), ThreadPoolExecutor(24) as pool, ThreadPoolExecutor(1) as ahead:
        cfg, load, specs = exported_source(step, impl, pool) if name == "full" else native_source(name, step, impl)
        templ = eqx.filter_eval_shape(lambda: m.Transformer.init(cfg, key=jax.random.key(0)))
        outer = eqx.tree_at(lambda x: x.stacked_blocks, templ, None)
        block = eqx.filter_eval_shape(lambda: m.Block.init(cfg, key=jax.random.key(0)))
        model = materialize(outer, load(None), specs, mesh, "")
        tokens = jax.device_put(docs, NamedSharding(mesh, P(m._BATCH_AXES, None)))
        states = {INTACT: embed(model, tokens)}
        pending = ahead.submit(load, 0)
        for i in range(cfg.num_layers):
            data = pending.result()
            if i + 1 < cfg.num_layers:
                pending = ahead.submit(load, i + 1)
            if name == "full" and i in (0, 1, 2, 24, 25, 26):
                count_full(data, pool, step, i)
            layer = materialize(block, data, specs, mesh, BLOCK)
            states = advance(layer, states, i, mesh)
            jax.block_until_ready(states)
            del layer
            print("LAYER", name, step, i, round(time.monotonic() - started, 1), flush=True)
        assert len(states) == 34
        result = []
        for key, x in states.items():
            loss = np.asarray(score(model, x, tokens))
            assert loss.shape == (64,) and np.isfinite(loss).all() and (loss > 0).all()
            row = [name, step, *key, loss.tolist()]
            print("LADDER_LOSS", json.dumps(row), flush=True)
            result.append(row)
        (Path(os.environ["IRIS_OUTPUT_DIR"]) / f"{name}-{step}.json").write_text(json.dumps(result))
        print("END", name, step, round(time.monotonic() - started, 1), flush=True)


if __name__ == "__main__":
    Path(os.environ["IRIS_OUTPUT_DIR"]).mkdir(parents=True, exist_ok=True)
    configure_coreweave_s3()
    install(cutlass_kernel_cache())
    assert jax.default_backend() == "gpu"
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    impl = DEFAULT_DROPLESS_MOE_IMPLEMENTATION if float(jax.devices()[0].compute_capability) >= 10 else "sonic"
    docs = _proxy_documents(ROOT).reshape(2, 64, 1024)[:, :32].reshape(64, 1024)
    for job in sys.argv[1:]:
        name, step = job.split(":")
        run(name, int(step), docs, mesh, impl)
