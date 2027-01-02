# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Single-device JAX/Triton prototype for packed prefix attention, equal query and KV heads."""

import math

import jax
import jax.numpy as jnp
import jax_triton as jt
import triton
import triton.language as tl
from prefix_schedule import Layout, classify, compact

_TILE = 64


@triton.jit
def _allowed(Doc, Seg, Ctrl, qi, ki):
    same_doc = tl.load(Doc + qi)[:, None] == tl.load(Doc + ki)[None, :]
    same_seg = tl.load(Seg + qi)[:, None] == tl.load(Seg + ki)[None, :]
    text = (tl.load(Ctrl + qi)[:, None] == 0) & (qi[:, None] >= ki[None, :])
    return same_doc & tl.where(tl.load(Ctrl + ki)[None, :] != 0, same_seg, text)


@triton.jit
def _rows(
    Q,
    K,
    V,
    Doc,
    Seg,
    Ctrl,
    PartialCount,
    PartialIndex,
    FullCount,
    FullIndex,
    Dout,
    Lse,
    Delta,
    Result,
    Aux,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    SCALE: tl.constexpr,
    GRAD: tl.constexpr,
    TRANSPOSE: tl.constexpr,
):
    # A program owns one row of the tile graph. dK/dV uses the reverse graph.
    batch = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2)
    offset = (batch * S * H + head) * D
    stats = (batch * H + head) * S
    block = batch * (S // T) + row
    i = row * T + tl.arange(0, T)
    cols = tl.arange(0, D)
    own = offset + i[:, None] * (H * D) + cols[None, :]
    acc = tl.zeros((T, D), tl.float32)
    aux = tl.zeros((T, D), tl.float32)
    high = tl.full((T,), -1.0e30, tl.float32)
    denom = tl.zeros((T,), tl.float32)

    if TRANSPOSE:
        k = tl.load(K + own)
        v = tl.load(V + own)
    else:
        q = tl.load(Q + own)
        if GRAD:
            do = tl.load(Dout + own)
            lse = tl.load(Lse + stats + i)
            delta = tl.load(Delta + stats + i)

    for masked in tl.static_range(2):
        if masked == 0:
            count = tl.load(FullCount + block)
            indices = FullIndex + block * (S // T)
        else:
            count = tl.load(PartialCount + block)
            indices = PartialIndex + block * (S // T)

        for slot in range(count):
            j = tl.load(indices + slot) * T + tl.arange(0, T)
            other = offset + j[:, None] * (H * D) + cols[None, :]
            if TRANSPOSE:
                q = tl.load(Q + other)
                do = tl.load(Dout + other)
                lse = tl.load(Lse + stats + j)
                delta = tl.load(Delta + stats + j)
                score = tl.dot(k, tl.trans(q), input_precision="ieee") * SCALE
                if masked:
                    use = tl.trans(_allowed(Doc + batch * S, Seg + batch * S, Ctrl + batch * S, j, i))
                    score = tl.where(use, score, -float("inf"))
                prob = tl.exp(score - lse[None, :])
                ds = prob * (tl.dot(v, tl.trans(do), input_precision="ieee") - delta[None, :])
                acc += tl.dot(ds.to(q.dtype), q, input_precision="ieee")
                aux += tl.dot(prob.to(do.dtype), do, input_precision="ieee")
            else:
                k = tl.load(K + other)
                v = tl.load(V + other)
                score = tl.dot(q, tl.trans(k), input_precision="ieee") * SCALE
                if masked:
                    use = _allowed(Doc + batch * S, Seg + batch * S, Ctrl + batch * S, i, j)
                    score = tl.where(use, score, -float("inf"))
                if GRAD:
                    prob = tl.exp(score - lse[:, None])
                    ds = prob * (tl.dot(do, tl.trans(v), input_precision="ieee") - delta[:, None])
                    acc += tl.dot(ds.to(k.dtype), k, input_precision="ieee")
                else:
                    next_high = tl.maximum(high, tl.max(score, axis=1))
                    correction = tl.exp(high - next_high)
                    prob = tl.exp(score - next_high[:, None])
                    denom = denom * correction + tl.sum(prob, axis=1)
                    acc = acc * correction[:, None] + tl.dot(prob.to(v.dtype), v, input_precision="ieee")
                    high = next_high

    if GRAD:
        if TRANSPOSE:
            tl.store(Result + own, acc * SCALE)
        else:
            tl.store(Aux + own, acc * SCALE)
        if TRANSPOSE:
            tl.store(Aux + own, aux)
    else:
        tl.store(Result + own, acc / denom[:, None])
        tl.store(Aux + stats + i, high + tl.log(denom))


def _call(q, k, v, layout, lists, *, backward=None, transpose=False):
    batch, length, heads, dim = q.shape
    output = jax.ShapeDtypeStruct(q.shape, q.dtype)
    if backward is None:
        result = (output, jax.ShapeDtypeStruct((batch, heads, length), jnp.float32))
        inputs = (q, q, q)  # Dead arguments in the forward specialization.
    else:
        result = (output, output) if transpose else output
        inputs = backward
    return jt.triton_call(
        q,
        k,
        v,
        layout.document,
        layout.segment,
        layout.control.astype(jnp.int32),
        *lists,
        *inputs,
        *(() if isinstance(result, tuple) else (q,)),
        kernel=_rows,
        out_shape=result,
        grid=(batch, heads, length // _TILE),
        num_warps=4,
        num_stages=1,
        S=length,
        H=heads,
        D=dim,
        T=_TILE,
        SCALE=1 / math.sqrt(dim),
        GRAD=backward is not None,
        TRANSPOSE=transpose,
    )


def _forward(q, k, v, layout):
    if q.shape != k.shape or q.shape != v.shape or q.shape[:2] != layout.document.shape:
        raise ValueError("Expected matching local BSHD arrays and BS layout")
    partial, full = classify(layout, _TILE)
    forward = compact(partial, full)
    reverse = compact(partial.swapaxes(1, 2), full.swapaxes(1, 2))
    out, lse = _call(q, k, v, layout, forward)
    return out, (q, k, v, layout, forward, reverse, out, lse)


def _backward(residuals, upstream):
    q, k, v, layout, forward, reverse, out, lse = residuals
    delta = jnp.einsum("bshd,bshd->bhs", out.astype(jnp.float32), upstream.astype(jnp.float32))
    args = (upstream, lse, delta)
    dq = _call(q, k, v, layout, forward, backward=args)
    dk, dv = _call(q, k, v, layout, reverse, backward=args, transpose=True)
    return dq, dk, dv, None


@jax.custom_vjp
def attend(q, k, v, layout: Layout):
    """Compute BSHD prefix attention on one GPU with local, unpadded inputs."""
    return _forward(q, k, v, layout)[0]


attend.defvjp(_forward, _backward)
