# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Isolate two BF16 rounding sites in the projection-weight derivative.

This is a single-device JAX diagnostic. Run with XLA_FLAGS=--xla_allow_excess_precision=false.
The target is the derivative of one BF16 full batch, including its final BF16 rounding.
"""

import jax
import jax.numpy as jnp
import numpy as np
from compare import SEEDS, TOLERANCE, example
from jax.sharding import AxisType
from jax.sharding import PartitionSpec as P
from levanter.layers.linear import Linear
from levanter.layers.rms_norm import RmsNorm
from replicas import COUNTS, local_mean

LABELS = ("local means", "global denominator", "wide partials", "both changes")


@jax.jit
def variants(scale, weight, xs, targets, masks):
    x, target, mask = xs.reshape(8, 8), targets.reshape(8, 3), masks.reshape(8, 1)
    dtype = jnp.bfloat16
    _, _, full = local_mean(scale, weight, x, target, mask, dtype)
    norm = RmsNorm(scale, None, 1e-5, P(None))(x).astype(dtype)
    prediction = Linear(weight.astype(dtype), None, P(None, None))(norm, out_sharding=P(None, None))
    residuals = (prediction.astype(jnp.float32) - target).reshape(2, 4, 3)
    counts = masks.sum(axis=(1, 2))
    total = jnp.maximum(counts.sum(), 1.0)

    def weight_derivative(denominators, factors):
        dy = 2 * (masks * residuals) / jnp.maximum(3 * denominators[:, None, None], 1.0)
        partials = jnp.einsum(
            "bto,bti->boi", dy.astype(dtype), norm.reshape(2, 4, 8), preferred_element_type=jnp.float32
        )
        rounded = partials.astype(dtype).astype(jnp.float32)
        wide = (partials * factors[:, None, None]).sum(axis=0)
        narrow = (rounded * factors[:, None, None]).sum(axis=0)
        return narrow, wide.astype(dtype).astype(jnp.float32)

    baseline, wide = weight_derivative(counts, counts / total)
    global_scale, both = weight_derivative(jnp.full_like(counts, total), jnp.ones_like(counts))
    locals_ = [local_mean(scale, weight, xs[i], targets[i], masks[i], dtype)[2] for i in range(2)]
    weighted = (locals_[0] * counts[0] + locals_[1] * counts[1]) / total
    return full, weighted, jnp.stack([baseline, global_scale, wide, both])


def main():
    with jax.set_mesh(jax.make_mesh((1,), ("d",), axis_types=(AxisType.Explicit,))):
        outside = np.zeros(len(LABELS), dtype=int)
        for left, right in COUNTS:
            masks = (np.arange(4)[None, :] < np.array([[left], [right]])).astype("f")[:, :, None]
            group = np.zeros_like(outside)
            for seed in range(SEEDS):
                scale, weight, xs, targets = example(seed)
                args = scale, weight, xs[1:3], targets[1:3], masks
                full, weighted, tests = map(np.asarray, variants(*args))
                np.testing.assert_allclose(tests[0], weighted, rtol=TOLERANCE, atol=TOLERANCE)
                assert np.isfinite(tests).all() and np.isfinite(full).all()
                group += np.any(np.abs(tests - full) > TOLERANCE * (1 + np.abs(full)), axis=(1, 2))
            print(left, right, group)
            outside += group
        print(dict(zip(LABELS, outside.tolist(), strict=True)))


if __name__ == "__main__":
    main()
