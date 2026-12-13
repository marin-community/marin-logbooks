"""Run from the #12041 checkout after applying grouped-scan.patch."""
import argparse
import dataclasses
import json
import statistics
import time

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
from haliax import Axis

from levanter.grug.sharding import compact_grug_mesh
from levanter.inference.page_table import PageBatchInfo, PageTableSpec
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel


def _tiny_config(**overrides) -> SnowballConfig:
    base = dict(
        vocab_size=48,
        hidden_dim=32,
        intermediate_dim=64,
        shared_expert_intermediate_dim=48,
        num_experts=8,
        num_experts_per_token=2,
        num_layers=5,  # layer 3 => i%4==3 long; layer 4 => last long; 0..2 short
        num_heads=4,
        num_kv_heads=2,
        head_dim=12,  # 4*12=48 != hidden(32): q_proj is non-square, catches transpose bugs
        max_seq_len=32,
        sliding_window=4,
        qk_mult=1.37,
        layer_norm_eps=1e-5,
        initializer_std=0.02,
        # These are model-graph correctness tests at tiny seq lengths (8-10). Force the portable,
        # numerically-exact reference kernel so they run identically on CPU/GPU/TPU; the platform
        # default would pick TPU Splash, which requires the KV length to be a multiple of 128.
        attention_implementation="reference",
    )
    base.update(overrides)
    return SnowballConfig(**base)


def batch(length, start):
    pos = hax.named(jnp.arange(start, start + length), "position")
    info = PageBatchInfo(
        slot_ids=hax.named(jnp.array([0]), "seq"),
        page_indices=hax.named(jnp.array([[0, 1, 2, 3]]), ("seq", "page")),
        seq_lens=hax.named(jnp.array([start + length]), "seq"),
        cu_q_lens=hax.named(jnp.array([0, length]), "seq"),
        num_seqs=jnp.array(1),
        new_token_dests=pos,
        page_size=2,
        is_decode=bool(start),
    )
    return info, pos, hax.named(jnp.array([length - 1]), "position")


def forward(model, cache, ids, info, pos, selected):
    logits, cache = model.decode(ids, cache, info, pos, logit_positions=selected)
    return logits.array, cache


def run(n, repeats):
    config = _tiny_config(num_layers=n, sliding_window=3)
    model = SnowballLMHeadModel.init(Axis("vocab", config.vocab_size), config, key=jax.random.key(17))
    empty = model.initial_cache(PageTableSpec(num_pages=4, page_size=2, max_seqs=1), dtype=jnp.float32)
    variants = {"scan": model, "group": dataclasses.replace(model, _group_layer_scan=True),
                "unroll": model.with_unrolled_decode()}
    caches = dict.fromkeys(variants, empty)
    ids = hax.named(jnp.array([2, 7, 4, 9, 6]), "position")
    for stage, start in [("prefill", 0), ("decode1", 5), ("decode2", 6)]:
        info, pos, selected = batch(ids.size, start)
        jax.block_until_ready((variants, ids, caches))
        runs, timings, results = {}, {}, {}
        for name, variant in variants.items():
            args = (variant, caches[name], ids, info, pos, selected)
            t = time.perf_counter()
            lowered = jax.jit(forward).lower(*args)
            lowered_at = time.perf_counter()
            module = lowered.as_text()
            compiled = lowered.compile()
            compile_end = time.perf_counter()
            # Bind arguments as ordinary device buffers, including all weights.
            runs[name] = lambda call=compiled, a=args: jax.block_until_ready(call(*a))
            results[name] = runs[name]()
            timings[name] = []
            print(json.dumps(dict(n=n, stage=stage, arm=name, lower_s=lowered_at-t,
                                  compile_s=compile_end-lowered_at, ir_bytes=len(module.encode()),
                                  while_ops=module.count("stablehlo.while"),
                                  case_ops=module.count("stablehlo.case"))), flush=True)
        for i in range(repeats):
            names = list(runs)
            for name in names[i % 3:] + names[:i % 3]:
                t = time.perf_counter()
                runs[name]()
                timings[name].append(1000 * (time.perf_counter() - t))
        ref, ref_cache = results["scan"]
        ids = hax.named(jnp.argmax(ref, axis=-1).astype(jnp.int32), "position")
        for name, (scores, cache) in results.items():
            np.testing.assert_array_equal(np.argmax(scores, axis=-1), ids.array)
            np.testing.assert_allclose(scores, ref, rtol=1e-5, atol=1e-5)
            np.testing.assert_allclose(cache.kv_pages.array, ref_cache.kv_pages.array, rtol=1e-5, atol=1e-5)
            caches[name] = cache
            print(json.dumps(dict(n=n, stage=stage, arm=name, cpu_or_device_ms=statistics.median(timings[name]),
                                  token=int(ids.array[0]), logits_max_abs=float(jnp.max(jnp.abs(scores-ref))),
                                  kv_max_abs=float(jnp.max(jnp.abs(cache.kv_pages.array-ref_cache.kv_pages.array))))),
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", nargs="+", type=int, default=[26])
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    print(json.dumps({"backend": jax.default_backend(), "jax": jax.__version__}), flush=True)
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        for n in args.layers:
            run(n, args.repeats)
