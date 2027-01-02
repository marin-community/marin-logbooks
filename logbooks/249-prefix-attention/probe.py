# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic packed inputs and independent dense reference for prefix attention."""

import argparse
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from prefix_schedule import Layout, classify, compact


def packed(length: int, seed: int, batch: int = 2) -> Layout:
    """Pack uneven documents with control lengths straddling tile boundaries."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(batch):
        doc = seg = 0
        row = []
        while len(row) < length:
            if rng.random() < 0.3:
                doc += 1
                seg = 0
            row.extend([(doc, seg, True)] * int(rng.choice([1, 8, 24, 65, 135])))
            row.extend([(doc, seg, False)] * int(rng.choice([2, 63, 129, 258])))
            seg += 1
        rows.append(row[:length])
    docs, segments, roles = jnp.asarray(rows, dtype=jnp.int32).transpose(2, 0, 1)
    return Layout(docs, segments, roles.astype(jnp.bool_))


def dense_mask(layout: Layout) -> jax.Array:
    doc, seg, ctrl = layout
    pos = jnp.arange(doc.shape[1])
    same = doc[:, :, None] == doc[:, None, :]
    own = seg[:, :, None] == seg[:, None, :]
    text = ~ctrl[:, :, None] & (pos[:, None] >= pos[None, :])
    return same & jnp.where(ctrl[:, None, :], own, text)


def dense(q, k, v, layout):
    logits = jnp.einsum("bshd,bthd->bhst", q, k, preferred_element_type=jnp.float32)
    masked = jnp.where(dense_mask(layout)[:, None], logits / q.shape[-1] ** 0.5, -jnp.inf)
    return jnp.einsum("bhst,bthd->bshd", jax.nn.softmax(masked), v)


def check_schedule(layout: Layout, tile: int) -> None:
    batch, length = layout.document.shape
    partial_tiles, full_tiles = classify(layout, tile)
    mask = dense_mask(layout).reshape(batch, length // tile, tile, length // tile, tile)
    full = jnp.all(mask, axis=(2, 4))
    mixed = jnp.any(mask, axis=(2, 4)) & ~full
    for direction in [(0, 1, 2), (0, 2, 1)]:
        blocks = compact(partial_tiles.transpose(direction), full_tiles.transpose(direction))
        for expected, counts, indices in (
            (mixed, blocks.partial_count, blocks.partial_index),
            (full, blocks.full_count, blocks.full_index),
        ):
            expected = np.asarray(expected.transpose(direction))
            np.testing.assert_array_equal(counts[:, 0], expected.sum(axis=-1))
            active = np.arange(length // tile) < np.asarray(counts[:, 0, :, None])
            np.testing.assert_array_equal(np.asarray(indices[:, 0])[active], np.nonzero(expected)[2])


def check_attention(fn, layout: Layout, size: int, dtype, tolerance: float) -> None:
    shape = (*layout.document.shape, 2, size)
    q, k, v, upstream = jax.random.normal(jax.random.key(777), (4, *shape), dtype=dtype)

    @partial(jax.jit, static_argnums=0)
    def run(attend, q, k, v, upstream, layout):
        out, grad = jax.vjp(lambda x, y, z: attend(x, y, z, layout), q, k, v)
        return (out, *grad(upstream.astype(out.dtype)))

    want = run(dense, *(x.astype(jnp.float32) for x in (q, k, v, upstream)), layout)
    got = run(fn, q, k, v, upstream, layout)
    for label, actual, reference in zip(("out", "dQ", "dK", "dV"), got, want, strict=True):
        diff = jnp.abs(actual.astype(jnp.float32) - reference)
        print(label, "max", float(diff.max()), "mean", float(diff.mean()), flush=True)
        np.testing.assert_allclose(actual.astype(jnp.float32), reference, atol=tolerance, rtol=tolerance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    for width in (16, 64, 128):
        for seed in range(8):
            layout = packed(512, seed)
            check_schedule(layout, width)
            check_schedule(layout._replace(control=jnp.zeros_like(layout.control)), width)
        print("schedule OK", width, flush=True)
    for width in (64, 128):
        mixed, full = classify(packed(4096, 42), width)
        print("4096 tile", width, "partial", int(mixed.sum()), "full", int(full.sum()), "total", mixed.size)
    if args.gpu:
        from kernel import attend

        print(jax.devices(), flush=True)
        for size in (64, 128):
            print("head dimension", size, flush=True)
            check_attention(attend, packed(512, 42), size, jnp.float32, 1e-4)
            check_attention(attend, packed(512, 42), size, jnp.bfloat16, 0.04)
