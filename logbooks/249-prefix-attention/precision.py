# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the influence of dense dot precision, then time synchronized forward and backward."""

import time
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from kernel import attend
from probe import dense, packed


@partial(jax.jit, static_argnums=0)
def evaluate(fn, q, k, v, upstream, layout):
    out, grad = jax.vjp(lambda x, y, z: fn(x, y, z, layout), q, k, v)
    return out, *grad(upstream.astype(out.dtype))


def highest(q, k, v, layout):
    with jax.default_matmul_precision("highest"):
        return dense(q, k, v, layout)


def compare(size, dtype, tolerance):
    layout = packed(512, 42)
    args = tuple(jax.random.normal(jax.random.key(777), (4, 2, 512, 2, size), dtype=dtype))
    fp32 = tuple(x.astype(jnp.float32) for x in args)
    default = evaluate(dense, *fp32, layout)
    oracle = evaluate(highest, *fp32, layout)
    result = evaluate(attend, *args, layout)
    for label, default_value, want, actual in zip(("out", "dQ", "dK", "dV"), default, oracle, result, strict=True):
        err = jnp.abs(actual.astype(jnp.float32) - want)
        print(
            size,
            dtype,
            label,
            "JAX default vs highest max",
            float(jnp.max(jnp.abs(default_value - want))),
            "kernel vs highest max",
            float(err.max()),
            "mean",
            float(err.mean()),
            flush=True,
        )
        np.testing.assert_allclose(actual.astype(jnp.float32), want, atol=tolerance, rtol=tolerance)


def measure(length):
    layout = packed(length, 42)
    args = tuple(jax.random.normal(jax.random.key(777), (4, 2, length, 8, 128), dtype=jnp.bfloat16))
    for fn in (dense, attend):
        for _ in range(4):
            jax.block_until_ready(evaluate(fn, *args, layout))
        samples = []
        for _ in range(15):
            start = time.perf_counter()
            jax.block_until_ready(evaluate(fn, *args, layout))
            samples.append((time.perf_counter() - start) * 1000)
        print(length, fn.__name__, "median ms", np.median(samples), flush=True)


if __name__ == "__main__":
    print(jax.devices()[0].device_kind, jax.__version__, flush=True)
    for dim in (64, 128):
        compare(dim, jnp.float32, 1e-4)
        compare(dim, jnp.bfloat16, 0.04)
    for sequence_length in (1024, 2048, 4096):
        measure(sequence_length)
