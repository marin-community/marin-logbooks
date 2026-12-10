# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sweep the existing GPU paged decode split count at Snowball per-rank shapes."""

import functools
import json
import os
import statistics
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, PartitionSpec
from levanter.grug.attention._token_local import token_local_paged_decode

PAGE_SIZE = 128
PAGE_ROWS = 512
ROWS, KV_HEADS, GROUPS, HEAD_DIM = 8, 5, 4, 128
SCALE = HEAD_DIM**-0.5
MODEL_BASE = "3ca3c1ace32309094e817464064523bfeb296a46"
CASES = ((1, 4096, None), (2, 65535, None), (4, 32767, None), (8, 16383, None), (2, 65535, 2048), (8, 32767, 2048))


def make_inputs(case: tuple[int, int, int | None], index: int) -> tuple:
    live_rows, context, window = case
    pool = 2048 if window is None else 1024
    q_key, k_key, v_key, cache_key = jax.random.split(jax.random.key(173 + index), 4)
    q = jax.random.normal(q_key, (ROWS, KV_HEADS, GROUPS, HEAD_DIM), dtype=jnp.bfloat16)
    k = jax.random.normal(k_key, (ROWS, KV_HEADS, HEAD_DIM), dtype=jnp.bfloat16)
    v = jax.random.normal(v_key, (ROWS, KV_HEADS, HEAD_DIM), dtype=jnp.bfloat16)
    cache = jax.random.normal(cache_key, (pool, PAGE_SIZE, 2 * KV_HEADS, HEAD_DIM), dtype=jnp.bfloat16)

    physical_pages = np.random.default_rng(541 + index).permutation(pool)
    indices = np.full((ROWS, PAGE_ROWS), -1, dtype=np.int32)
    lengths = np.zeros(ROWS, dtype=np.int32)
    writes = np.full(ROWS, -1, dtype=np.int32)
    cursor = 0
    for row in range(live_rows):
        upper = context - row
        lower = 0 if window is None else max(upper - window, 0)
        first_page, last_page = lower // PAGE_SIZE, (upper - 1) // PAGE_SIZE
        count = last_page - first_page + 1
        indices[row, first_page : last_page + 1] = physical_pages[cursor : cursor + count]
        lengths[row] = upper
        writes[row] = indices[row, last_page] * PAGE_SIZE + (upper - 1) % PAGE_SIZE
        cursor += count
    return q, k, v, cache, jnp.asarray(indices), jnp.asarray(lengths), jnp.asarray(writes)


def reference(args: tuple, case: tuple[int, int, int | None]) -> tuple[jax.Array, jax.Array]:
    q, k, v, cache, indices, lengths, writes = args
    live_rows, _, window = case
    updated = cache.at[writes[:live_rows] // PAGE_SIZE, writes[:live_rows] % PAGE_SIZE].set(
        jnp.stack((k[:live_rows], v[:live_rows]), axis=-2).reshape(live_rows, 2 * KV_HEADS, HEAD_DIM)
    )
    results = []
    lengths_host = np.asarray(lengths)
    for row in range(live_rows):
        upper = int(lengths_host[row])
        lower = 0 if window is None else max(upper - window, 0)
        pos = jnp.arange(lower, upper, dtype=jnp.int32)
        values = updated[indices[row, pos // PAGE_SIZE], pos % PAGE_SIZE].astype(jnp.float32)
        logits = jnp.einsum("hgd,thd->hgt", q[row].astype(jnp.float32), values[:, 0::2]) * SCALE
        output = jnp.einsum("hgt,thd->hgd", jax.nn.softmax(logits, axis=-1), values[:, 1::2])
        results.append(output.astype(q.dtype))
    return jnp.pad(jnp.stack(results), ((0, ROWS - live_rows), (0, 0), (0, 0), (0, 0))), updated


def run_case(case: tuple[int, int, int | None], index: int, device_type: str) -> list[dict]:
    args = make_inputs(case, index)
    dense, expected_cache = reference(args, case)
    args = tuple(jax.reshard(value, PartitionSpec("expert")) for value in args)
    jax.block_until_ready((args, dense, expected_cache))
    results = []
    for splits in (16, 4, 8, 32, 64):
        launch = jax.jit(
            functools.partial(
                token_local_paged_decode, scale=SCALE, sliding_window=case[2], max_splits=splits, row_axes="expert"
            ),
            donate_argnums=(3,),
        )
        cache = jax.block_until_ready(args[3].copy())
        start = time.monotonic()
        executable = launch.lower(*args).compile()
        actual, cache = jax.block_until_ready(executable(*args[:3], cache, *args[4:]))
        compile_time = time.monotonic() - start
        cache_equal = bool(jnp.array_equal(cache, expected_cache))
        for _ in range(4):
            _, cache = jax.block_until_ready(executable(*args[:3], cache, *args[4:]))
        samples = []
        for _ in range(32):
            start = time.perf_counter()
            _, cache = jax.block_until_ready(executable(*args[:3], cache, *args[4:]))
            samples.append(time.perf_counter() - start)

        dense_f32 = np.asarray(dense, dtype=np.float32)
        actual_f32 = np.asarray(actual, dtype=np.float32)
        max_error = float(np.max(np.abs(dense_f32 - actual_f32)))
        within_tolerance = bool(np.allclose(actual_f32, dense_f32, atol=2e-4, rtol=8e-3))
        row = {
            "kernel": "gpu_paged_attention",
            "implementation": "Snowball rank-local KV append plus split-K read",
            "shape": {"query": list(args[0].shape), "pages": list(args[3].shape), "work": case},
            "dtype": "bfloat16",
            "backend": "gpu",
            "device_type": device_type,
            "device_count": 1,
            "block_sizes": {"max_splits": splits},
            "compile_time": compile_time,
            "steady_state_time": statistics.median(samples),
            "error": None if cache_equal and within_tolerance else "cache or attention differs from the reference",
            "max_absolute_error": max_error,
            "cache_equal": cache_equal,
            "git_sha": MODEL_BASE,
            "xla_flags": os.getenv("XLA_FLAGS", ""),
            "backend_env": os.getenv("JAX_PLATFORMS", ""),
        }
        results.append(row)
        print("RANK_SPLITS " + json.dumps(row, sort_keys=True), flush=True)
    return results


def main():
    devices = jax.devices("gpu")
    assert len(devices) == 1 and "H100" in devices[0].device_kind
    with jax.set_mesh(Mesh(np.array(devices), ("expert",), axis_types=(AxisType.Explicit,))):
        rows = [row for index, case in enumerate(CASES) for row in run_case(case, index, devices[0].device_kind)]
    output = Path(os.environ["IRIS_OUTPUT_DIR"]) / "rank-decode-splits.json"
    output.write_text(json.dumps(rows, indent=2) + "\n")
    assert all(row["error"] is None for row in rows)


if __name__ == "__main__":
    main()
