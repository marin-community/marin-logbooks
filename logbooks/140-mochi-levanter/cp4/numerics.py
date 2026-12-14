# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic MoE probes for a frozen CP4 pair, with CPU-only transport emulation."""

import argparse
import json
import sys
from contextlib import ExitStack
from importlib import util
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from levanter.grug._moe import ep_ragged_all_to_all as candidate


def load(name, root):
    p = root / "lib/levanter/src/levanter/grug/_moe/ep_ragged_all_to_all.py"
    spec = util.spec_from_file_location(name, p)
    m = util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


# Each sender publishes (peer, expert, input offset, count, destination offset).
# Each receiver looks up its own output row in the incoming ranges.
def cpu_transport(operand, output, input_offsets, send_sizes, output_offsets, recv_sizes, *, axis_name):
    s = jax.lax.axis_index(axis_name)

    def gather(x):
        return jax.lax.all_gather(x, axis_name)

    args = gather(jnp.stack([input_offsets, send_sizes, output_offsets], axis=-1))
    n = args.shape[0]
    a = args.reshape(n, n, -1, 3)[:, s].reshape(-1, 3)
    row = jnp.arange(output.shape[0], dtype=jnp.int32)
    relative = row[None, :] - a[:, 2, None]
    hit = (relative >= 0) & (relative < a[:, 1, None])
    sender = (jnp.arange(a.shape[0]) // (a.shape[0] // n)) * operand.shape[0]
    index = jnp.sum(jnp.where(hit, relative + a[:, 0, None] + sender[:, None], 0), axis=0)
    rows = gather(operand).reshape(-1, operand.shape[-1])[index]
    correct = jnp.all(a[:, 1] == recv_sizes) & jnp.all(jnp.sum(hit, axis=0) <= 1)
    return jnp.where(correct, jnp.where(jnp.any(hit, axis=0)[:, None], rows, output), jnp.nan)


S, E, T, H, INNER, K = 4, 16, 32, 16, 8, 8
seed = np.random.default_rng(7)


def mk(shape, scale=1):
    return jnp.array(seed.standard_normal(shape) * scale, dtype=jnp.float32)


x = mk((S, T, H))
a = mk((S, E, H, 2 * INNER), 1 / H**0.5)
b = mk((S, E, INNER, H), 1 / INNER**0.5)
w = jax.nn.softmax(mk((S, T, K)), axis=-1)
dy = mk(x.shape)
balanced = (np.arange(S * T * K).reshape(S, T, K) % (S * E)).astype(np.int32)
skew = balanced.copy()
skew[:, :, :5] = np.arange(5)
skew[:, :, 5:] = 8 + balanced[:, :, 5:] % (S * E - 8)
for seq in skew.reshape(-1, K):
    seed.shuffle(seq)
valid = np.ones((S, T), bool)
pad = valid.copy()
pad[1, 20:] = False
pad[3, :] = False


def fwd(m, experts=S * E):
    def rank(x, w, a, b, r, v):
        opts = (
            dict(capacity_factor=None, pooled_transport_capacity_factor=1.125)
            if m is control
            else dict(
                capacity_factor=1.625,
                overflow_rounds=m.OverflowRounds(rows_per_token=4),
            )
        )
        y, c = m._moe_mlp_ep_ragged_a2a_local(
            x,
            r,
            w,
            v,
            a,
            b,
            activation_fn=jax.nn.silu,
            num_experts=experts,
            token_sharding_axes=("expert",),
            **opts,
        )
        return y, (
            c.dropped,
            c.overflow_round_count if m is not control else jnp.int32(-1),
        )

    return jax.jit(jax.vmap(vb(rank), axis_name="expert"))


def dense(x, w, a, b, r, v):
    u = jnp.einsum("sth,stkhp->stkp", x, a.reshape(-1, H, 2 * INNER)[r])
    gate, up = jnp.split(u, 2, axis=-1)
    y = jnp.einsum("stki,stkih->stkh", jax.nn.silu(gate) * up, b.reshape(-1, INNER, H)[r])
    out = jnp.einsum("stkh,stk->sth", y, w, preferred_element_type=jnp.float32).astype(x.dtype)
    return jnp.where(v[..., None], out, 0), (jnp.zeros((S,)), jnp.zeros((S,)))


def vb(fn):
    @jax.jit
    def run(x, w, a, b, r, v, dy):
        y, pb, aux = jax.vjp(lambda x, w, a, b: fn(x, w, a, b, r, v), x, w, a, b, has_aux=True)
        return (y, *pb(dy)), aux

    return run


def cmp(lhs, rhs):
    out = {}
    for name, left, r in zip(["y", "dx", "dgate", "d13", "d2"], lhs, rhs, strict=True):
        left, r = map(lambda u: np.array(u, np.float64), (left, r))
        assert np.isfinite(left).all() and np.isfinite(r).all()
        out[name] = [
            float(np.linalg.norm(left - r) / max(np.linalg.norm(r), 1e-30)),
            float(np.mean(left != r)),
            float(np.max(np.abs(left - r))),
        ]
    return out


def repeated_prompts(pooled, variant):
    """Check two groups of eight copies at four degrees of routing skew."""
    S, E, T, K, H, INNER = 16, 24, 16, 8, 16, 8
    rng = np.random.default_rng(101)

    def normal(shape, scale=1):
        return jnp.array(rng.standard_normal(shape) * scale, dtype=jnp.bfloat16)

    def dup(x):
        return jnp.repeat(x, S // 2, axis=0)

    x = dup(normal((2, T, H)))
    a = normal((S, E, H, INNER * 2), 1 / H**0.5)
    b = normal((S, E, INNER, H), 1 / INNER**0.5)
    w = dup(jax.nn.softmax(normal((2, T, K)).astype(jnp.float32), axis=-1).astype(jnp.bfloat16))
    dy = dup(normal((2, T, H)))
    v = jnp.ones((S, T), bool)
    routes = np.argsort(rng.random((2, T, S * E - 12)), axis=-1)[:, :, :K] + 12
    routes = routes.astype(np.int32)

    def diff(y):
        y = np.asarray(y, np.float32).reshape(2, 8, T, H)
        return [
            int(np.any(y != y[:, :1], axis=(1, 3)).sum()),
            int(np.sum(y != y[:, :1])),
        ]

    with patch.object(jax.lax, "ragged_all_to_all", cpu_transport):
        control, shared = fwd(pooled, S * E), fwd(candidate, S * E)
        for count in (0, 6, 8, 12):
            hot = routes.copy()
            hot[:, :count, 0] = 0
            r = dup(jnp.array(hot))
            a1, (left_drops, _) = control(x, w, a, b, r, v, dy)
            a2, (drops, rnd) = shared(x, w, a, b, r, v, dy)
            assert int(drops.max()) == int(left_drops.max()) == 0
            c, aout = diff(a1[0]), diff(a2[0])
            assert c[0] == 0
            if variant != "shared":
                np.testing.assert_array_equal(a1[0], a2[0])
            if variant in ("paired", "direct"):
                np.testing.assert_array_equal(a1[1], a2[1])
            ys = []
            for slot in range(K):
                gate = jnp.zeros_like(w).at[:, :, slot].set(1)
                p, _ = shared(x, gate, a, b, r, v, dy)
                ys.append(p[0])
            once = jnp.einsum(
                "stkh,stk->sth",
                jnp.stack(ys, axis=2),
                w,
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            np.testing.assert_array_equal(a1[0], once)
            result = dict(
                hot_per_sender=count,
                rounds=int(rnd.max()),
                control_y=c,
                shared_y=aout,
                shared_once_y=diff(once),
                control_dx=diff(a1[1]),
                shared_dx=diff(a2[1]),
                metrics=cmp(a2, a1),
            )
            print(result, flush=True)


def one_pass(x, w, a, b, r, v):
    y, c = control._moe_mlp_ep_ragged_a2a_local(
        x,
        r,
        w,
        v,
        a,
        b,
        activation_fn=jax.nn.silu,
        num_experts=S * E,
        token_sharding_axes=("expert",),
        capacity_factor=None,
    )
    return y, (c.dropped,)


def shared_schedule(counts):
    chunk = candidate.capacity_block_experts(E)
    cap = int(np.ceil(1.625 * T * K / (E // chunk)))
    mask = np.arange(S * E) % E // chunk
    first = sum(
        candidate._clip_receiver_group_sizes(
            jnp.where(mask[None, :] == i, counts, 0),
            local_expert_size=E,
            receiver_capacity=cap,
        )
        for i in range(E // chunk)
    )
    yield first
    pending = counts - first
    while pending.sum():
        batch = candidate._overflow_round_sizes(pending, local_experts=E, capacity=4 * T)
        assert batch.sum() > 0
        yield batch
        pending = pending - batch


def pooled_schedule(counts):
    pending = counts
    while pending.sum():
        batch = candidate._clip_receiver_group_sizes(pending, local_expert_size=E, receiver_capacity=int(1.125 * T * K))
        yield batch
        pending = pending - batch


def weight_splits():
    counts = jnp.array([np.bincount(seq.ravel(), minlength=S * E) for seq in skew], dtype=jnp.int32)
    schedules = [list(shared_schedule(counts)), list(pooled_schedule(counts))]
    for schedule in schedules:
        np.testing.assert_array_equal(sum(schedule), counts)
    params = (*tuple(z.astype(jnp.bfloat16) for z in (x, w, a, b)), skew, valid, dy.astype(jnp.bfloat16))
    with patch.object(jax.lax, "ragged_all_to_all", cpu_transport):
        funcs = [
            fwd(candidate),
            fwd(control),
            jax.jit(jax.vmap(vb(one_pass), axis_name="expert")),
        ]
        shared, pooled, reference = [fn(*params)[0] for fn in funcs]
    result = {}
    for name, got, schedule in zip(("shared", "pooled"), (shared, pooled), schedules, strict=True):
        for y, z in zip(got[:3], reference[:3], strict=True):
            np.testing.assert_array_equal(y, z)
        extras = {}
        groups = np.array(schedule).sum(axis=1).T
        split = np.flatnonzero(np.sum(groups > 0, axis=1) > 1)
        extras["split"] = {int(k): list(map(int, groups[k][groups[k] > 0])) for k in split}
        for i, key in ((3, "dW13"), (4, "dW2")):
            diff = (np.asarray(got[i], np.float64) - np.asarray(reference[i], np.float64)).reshape(S * E, -1)
            changed = np.flatnonzero(np.any(diff != 0, axis=1))
            extras[key] = list(map(int, changed))
            np.testing.assert_array_equal(changed, split)
        result[name] = extras
    print(json.dumps(result, indent=2))


def zero_gates(original):
    counts = jnp.array([np.bincount(seq.ravel(), minlength=S * E) for seq in skew], dtype=jnp.int32)
    schedule = shared_schedule(counts)
    first = next(schedule)
    zeros = np.ones_like(skew, bool)
    zeros[:, :, ::2] = False
    overflow = np.zeros_like(zeros)
    for s in range(S):
        for e in range(S * E):
            hit = np.flatnonzero(skew[s].ravel() == e)
            overflow[s].ravel()[hit[int(first[s, e]) :]] = True
    report = {}
    with patch.object(jax.lax, "ragged_all_to_all", cpu_transport):
        for dtype in (jnp.bfloat16, jnp.float32):
            params = (*tuple(z.astype(dtype) for z in (x, w.at[:, :, 1::2].set(0), a, b)), skew, valid, dy.astype(dtype))
            data = {}
            for name, m in [
                ("control", control),
                ("original", original),
                ("fixed", candidate),
            ]:
                (_, _, dgate, _, _), (drop, _) = fwd(m)(*params)
                assert int(drop.max()) == 0
                if name == "control":
                    ref = dgate
                elif name == "fixed":
                    np.testing.assert_array_equal(ref, dgate)
                data[name + "_mismatch"] = int(np.sum(np.asarray(dgate) != np.asarray(ref)))
                data[name] = [
                    (int(np.sum(z)), int(np.count_nonzero(np.asarray(dgate)[z])))
                    for z in [zeros & ~overflow, zeros & overflow]
                ]
            report[dtype.__name__] = data
    print(json.dumps(report, indent=2))


def side_kernel(module):
    def select(fn, dtype):
        return module._RaggedDotExpertMlp(fn, module._RoutingWeightGradient.EXPERT_SIDE)

    return select


def precision_cases(original, variant, side):
    """Check activations, input and gate gradients, plus both expert projections."""
    with ExitStack() as stack:
        stack.enter_context(patch.object(jax.lax, "ragged_all_to_all", cpu_transport))
        modules = (control, candidate, original)
        if side:
            for module in modules:
                stack.enter_context(patch.object(module, "_select_expert_mlp", side_kernel(module)))
        f, g, h = map(fwd, modules)
        ref = vb(dense)
        for dtype in (jnp.float32, jnp.bfloat16):
            for name, r, v in [
                ("balanced", balanced, valid),
                ("skew", skew, valid),
                ("padded", skew, pad),
                ("zero", skew, valid),
                ("empty", skew, np.zeros_like(valid)),
            ]:
                weights = w.at[:, :, 1::2].set(0) if name == "zero" else w
                inputs = (*tuple(z.astype(dtype) for z in (x, weights, a, b)), r, v, dy.astype(dtype))
                expected, (left, _) = f(*inputs)
                got, (drops, rounds) = g(*inputs)
                before, (prior, _) = h(*inputs)
                assert int(drops.max()) == int(left.max()) == int(prior.max()) == 0
                print(
                    "side",
                    side,
                    dtype,
                    name,
                    "rounds",
                    int(rounds.max()),
                    "vs pooled",
                    cmp(got, expected),
                    flush=True,
                )
                if dtype == jnp.float32 and not side and name in ("balanced", "skew", "padded"):
                    t, _ = ref(*inputs)
                    for result in (expected, got):
                        assert max(z[0] for z in cmp(result, t).values()) < 1e-5
                if variant != "shared":
                    np.testing.assert_array_equal(got[0], expected[0])
                if variant in ("paired", "direct"):
                    np.testing.assert_array_equal(got[1], expected[1])
                if variant == "direct":
                    np.testing.assert_array_equal(got[2], expected[2])
                    for i in (3, 4):
                        np.testing.assert_array_equal(got[i], before[i])
                    if name == "zero" and not side:
                        assert np.all(np.asarray(got[2][:, :, 1::2]) != 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=Path)
    parser.add_argument("shared_pair", type=Path)
    parser.add_argument("variant", choices=["shared", "one", "paired", "direct"])
    args = parser.parse_args()
    if jax.default_backend() != "cpu":
        raise ValueError("Use JAX_PLATFORMS=cpu for this diagnostic")
    expected = args.pair / "candidate/lib/levanter/src/levanter/grug/_moe/ep_ragged_all_to_all.py"
    if Path(candidate.__file__).resolve() != expected.resolve():
        raise ValueError("Run with the candidate from this pair on PYTHONPATH")
    control = load("pooled", args.pair / "control")
    original = load("original", args.shared_pair / "candidate")
    for side in (False, True):
        precision_cases(original, args.variant, side)
    repeated_prompts(control, args.variant)
    if args.variant == "direct":
        weight_splits()
        zero_gates(original)
