# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

from functools import partial
from typing import NamedTuple

import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

from levanter.grug.attention._paged_gpu import gpu_paged_attention
from levanter.layers.paged_attention import _tpu_v3_available, ragged_paged_attention_append
from levanter.inference.page_table import PageBatchInfo
from levanter.inference.utils import INVALID
from levanter.testing.devices import use_test_devices


class _PagedCase(NamedTuple):
    q: jax.Array
    kv_pages: jax.Array
    kv_lens: jax.Array
    page_indices: jax.Array
    cu_q_lens: jax.Array
    num_seqs: jax.Array

    def batch_info(self, destinations=None):
        if destinations is None:
            destinations = jnp.full(self.q.shape[0], -1, jnp.int32)
        return PageBatchInfo(
            slot_ids=hax.named(jnp.arange(self.kv_lens.size, dtype=jnp.int32), "seq"),
            page_indices=hax.named(self.page_indices, ("seq", "page")),
            seq_lens=hax.named(self.kv_lens, "seq"),
            cu_q_lens=hax.named(self.cu_q_lens, "seq"),
            num_seqs=self.num_seqs,
            new_token_dests=hax.named(destinations, "position"),
            page_size=self.kv_pages.shape[1],
        )


def _attend_cached(q, pages, lengths, indices, offsets, count, **kwargs):
    args = _PagedCase(q, pages, lengths, indices, offsets, count)
    return ragged_paged_attention_append(q, pages, args.batch_info(), **kwargs)


_SCALE = 0.17


def _mixed_case(dtype, kv_heads=2):
    rng = np.random.default_rng(12)
    q = rng.normal(size=(8, kv_heads, 3, 32)).astype(np.float32)
    pages = rng.normal(size=(7, 4, 2 * kv_heads, 32)).astype(np.float32)
    pages[0] = np.nan
    indices = np.array([[4, 2, -1], [6, 1, 3], [-1, -1, -1]], np.int32)
    lengths = np.array([7, 10, -1], np.int32)
    offsets = np.array([0, 3, 4, -1], np.int32)
    args = (q, pages, lengths, indices, offsets, np.array(2, np.int32))
    return _PagedCase(*(jnp.asarray(x, dtype if i < 2 else None) for i, x in enumerate(args)))


def _dense_reference(args, window, cap, scale):
    q, pages, lengths, indices, offsets, num_seqs = (np.asarray(x) for x in args)
    output = np.zeros_like(q, dtype=np.float32)
    for seq in range(int(num_seqs)):
        length = int(lengths[seq])
        tokens = pages[indices[seq, : (length + pages.shape[1] - 1) // pages.shape[1]]].reshape(
            -1, pages.shape[2], pages.shape[3]
        )
        for token in range(int(offsets[seq]), int(offsets[seq + 1])):
            position = length - int(offsets[seq + 1]) + token
            begin = 0 if window is None else max(0, position - window + 1)
            keys = tokens[begin : position + 1, 0::2]
            values = tokens[begin : position + 1, 1::2]
            for head in range(q.shape[1]):
                logits = q[token, head].astype(np.float32) @ keys[:, head].T * np.float32(scale)
                if cap is not None:
                    logits = np.float32(cap) * np.tanh(logits / np.float32(cap))
                logits -= np.max(logits, axis=-1, keepdims=True)
                probabilities = np.exp(logits)
                probabilities /= probabilities.sum(axis=-1, keepdims=True)
                output[token, head] = probabilities @ values[:, head]
    return output.astype(q.dtype)


@pytest.mark.parametrize("window,cap", [(None, None), (1, None), (5, 1.5)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_grug_paged_attention_mixed_prefixes_match_reference(window, cap, dtype):
    args = _mixed_case(dtype)
    fn = jax.jit(partial(_attend_cached, sliding_window=window, soft_cap=cap, implementation="reference"))
    actual, unchanged = fn(*args, sm_scale=jnp.array(_SCALE))
    np.testing.assert_array_equal(unchanged.astype(jnp.float32), args.kv_pages.astype(jnp.float32))
    expected = _dense_reference(args, window, cap, _SCALE)
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), atol=1e-5, rtol=1e-5)


def test_grug_paged_attention_empty_batch_returns_zeros():
    args = _mixed_case(jnp.float32)._replace(num_seqs=jnp.array(0, jnp.int32))
    fn = jax.jit(partial(_attend_cached, implementation="reference", sm_scale=_SCALE))
    empty, _ = fn(*args)
    np.testing.assert_array_equal(empty, jnp.zeros_like(args.q))


@pytest.mark.parametrize("num_devices,cache_head_axis", [(2, "model"), (1, None)])
def test_grug_paged_attention_explicit_head_sharding_matches_reference(num_devices, cache_head_axis):
    with use_test_devices(num_devices) as devices:
        args = _mixed_case(jnp.float32)
        mesh = Mesh(np.asarray(devices), ("model",), axis_types=(AxisType.Explicit,))
        specs = (P(None, "model", None, None), P(None, None, cache_head_axis, None), P(), P(), P(), P())
        with jax.set_mesh(mesh):
            sharded = tuple(
                jax.device_put(arg, NamedSharding(mesh, spec)) for arg, spec in zip(args, specs, strict=True)
            )
            actual, _ = jax.jit(
                partial(_attend_cached, sm_scale=_SCALE, sliding_window=5, implementation="reference")
            )(*sharded)
        np.testing.assert_allclose(actual, _dense_reference(args, 5, None, _SCALE), atol=1e-5, rtol=1e-5)
        assert actual.sharding == sharded[0].sharding


@pytest.mark.parametrize("window", [None, 257])
def test_grug_gpu_split_decode_matches_reference_in_interpret_mode(window):
    rng = np.random.default_rng(37)
    args = _PagedCase(
        jnp.asarray(rng.normal(size=(4, 1, 4, 128)), jnp.bfloat16),
        jnp.asarray(rng.normal(size=(8, 128, 2, 128)), jnp.bfloat16),
        jnp.array([643], jnp.int32),
        jnp.array([[6, 1, 3, 2, 5, 4, -1]], jnp.int32),
        jnp.array([0, 1], jnp.int32),
        jnp.array(1, jnp.int32),
    )
    upper = jnp.array([643, 0, 0, 0], jnp.int32)
    lower = jnp.zeros_like(upper) if window is None else jnp.maximum(0, upper - window)
    bounds = jnp.stack((lower, upper), axis=-1)
    pages = jnp.broadcast_to(jnp.maximum(args.page_indices, 0), (args.q.shape[0], args.page_indices.shape[1]))
    scale = 128**-0.5
    with jax.default_device(jax.devices("cpu")[0]):
        actual = jax.jit(partial(gpu_paged_attention, max_splits=16, interpret=True))(
            args.q, args.kv_pages, pages, bounds, scale
        )
    expected = _dense_reference(args, window, None, scale)
    np.testing.assert_allclose(actual.astype(jnp.float32), expected.astype(np.float32), atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA paged attention")
@pytest.mark.parametrize("window", [None, 129, 101])
@pytest.mark.parametrize("query_capacity, query_length", [(8, 1), (256, 31)])
def test_grug_gpu_paged_attention_matches_reordered_cached_prefix(window, query_capacity, query_length):
    pytest.importorskip("cutlass.jax")
    rng = np.random.default_rng(37)
    pages = rng.normal(size=(8, 128, 2, 128))
    pages[0] = np.nan  # Unallocated page used as a dummy by gathers.
    pages[4, 3:] = np.nan  # Last allocated page extends past the live sequence.
    args = _PagedCase(
        jnp.asarray(rng.normal(size=(query_capacity, 1, 4, 128)), jnp.bfloat16),
        jnp.asarray(pages, jnp.bfloat16),
        jnp.array([643], jnp.int32),
        jnp.array([[6, 1, 3, 2, 5, 4, -1, -1]], jnp.int32),
        jnp.array([0, query_length], jnp.int32),
        jnp.array(1, jnp.int32),
    )
    scale = 128**-0.5
    expected = _dense_reference(args, window, None, scale)
    if window is not None:
        # A 31-token suffix with a 101-token window starts on the page boundary
        # at 512. The tile immediately before it has already been evicted.
        first_page = (643 - query_length + 1 - window) // 128
        # Pack the remaining physical pages in reverse order. Logical keys above
        # the size of the compacted pool must still participate in attention.
        live_pages = args.page_indices[0, first_page:6][::-1]
        indices = jnp.full_like(args.page_indices, INVALID)
        indices = indices.at[0, first_page:6].set(jnp.arange(live_pages.size - 1, -1, -1))
        args = args._replace(kv_pages=args.kv_pages[live_pages], page_indices=indices)
    implementation = "gpu_decode" if query_length == 1 else "gpu_prefill"
    actual, _ = jax.jit(partial(_attend_cached, implementation=implementation, sm_scale=scale, sliding_window=window))(
        *args
    )
    np.testing.assert_allclose(actual.astype(jnp.float32), expected.astype(np.float32), atol=2e-4, rtol=8e-3)
    np.testing.assert_array_equal(actual[query_length:], jnp.zeros_like(actual[query_length:]))


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA paged attention")
@pytest.mark.parametrize("query_capacity", [128, 256, 1024])
@pytest.mark.parametrize("window", [None, 129])
def test_grug_gpu_paged_attention_matches_distinct_packed_prefixes(query_capacity, window):
    pytest.importorskip("cutlass.jax")
    rng = np.random.default_rng(12)
    pages = rng.normal(size=(10, 128, 2, 128))
    pages[0] = np.nan
    args = _PagedCase(
        jnp.asarray(rng.normal(size=(query_capacity, 1, 4, 128)), jnp.bfloat16),
        jnp.asarray(pages, jnp.bfloat16),
        jnp.array([385, 262, -1], jnp.int32),
        jnp.array([[3, 1, 7, 2], [6, 4, 5, -1], [-1, -1, -1, -1]], jnp.int32),
        jnp.array([0, 16, 49, -1], jnp.int32),
        jnp.array(2, jnp.int32),
    )
    scale = 128**-0.5
    actual, _ = jax.jit(partial(_attend_cached, implementation="gpu_prefill", sm_scale=scale, sliding_window=window))(
        *args
    )
    expected = _dense_reference(args, window, None, scale)
    np.testing.assert_allclose(actual.astype(jnp.float32), expected.astype(jnp.float32), atol=2e-4, rtol=8e-3)
    np.testing.assert_array_equal(actual[49:], jnp.zeros_like(actual[49:]))


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="CUDA paged attention")
@pytest.mark.parametrize("window", [None, 2048])
def test_gpu_sharded_heads_prefill_and_decode_64k(window):
    pytest.importorskip("cutlass.jax")
    page_size, dim, heads, context = 128, 128, 2, 65536
    target = context - 1
    page_count = context // page_size
    # The two heads have different prefix values. A single dominating logit at
    # the first visible key tests both the left edge and the reversed page map.
    start = 0 if window is None else target - window
    physical = page_count - 1 - start // page_size
    pages = jnp.zeros((page_count, page_size, 2 * heads, dim), jnp.bfloat16)
    pages = pages.at[physical, start % page_size, 0::2, :].set(16)
    pages = pages.at[physical, start % page_size, 1::2, :].set(jnp.array([[2], [5]], jnp.bfloat16))
    pages = pages.at[0, -1].set(jnp.nan)
    queries = jnp.ones((128, heads, 4, dim), jnp.bfloat16)
    case = _PagedCase(
        queries,
        pages,
        jnp.array([target], jnp.int32),
        jnp.arange(page_count - 1, -1, -1, dtype=jnp.int32)[None],
        jnp.array([0, 1], jnp.int32),
        jnp.array(1, jnp.int32),
    )
    expected = np.zeros(queries.shape, np.float32)
    expected[0, 0] = 2
    expected[0, 1] = 5
    with use_test_devices(2) as devices:
        mesh = Mesh(np.array(devices), ("model",), axis_types=(AxisType.Explicit,))
        specs = (P(None, "model"), P(None, None, "model"), P(), P(), P(), P())
        with jax.set_mesh(mesh):
            sharded = tuple(
                jax.device_put(arg, NamedSharding(mesh, spec)) for arg, spec in zip(case, specs, strict=True)
            )
            for impl in ("gpu_prefill", "gpu_decode"):
                actual, _ = jax.jit(
                    partial(_attend_cached, sm_scale=dim**-0.5, sliding_window=window, implementation=impl)
                )(*sharded)
                np.testing.assert_array_equal(actual, expected)
                assert actual.sharding.is_equivalent_to(sharded[0].sharding, ndim=actual.ndim)


@pytest.mark.tpu
@pytest.mark.skipif(jax.default_backend() != "tpu", reason="TPU Pallas kernel")
@pytest.mark.parametrize("runtime_scale", [False, True])
@pytest.mark.parametrize("kv_heads", [2, 3])
def test_grug_tpu_paged_attention_matches_reference(runtime_scale, kv_heads):
    args = _mixed_case(jnp.float32, kv_heads)
    fn = partial(_attend_cached, sliding_window=5, implementation="tpu")
    actual, _ = (
        jax.jit(fn)(*args, sm_scale=jnp.array(_SCALE))
        if runtime_scale
        else jax.jit(partial(fn, sm_scale=_SCALE))(*args)
    )
    expected = _dense_reference(args, 5, None, _SCALE)
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), atol=1e-4, rtol=1e-4)


@pytest.mark.tpu
@pytest.mark.skipif(jax.default_backend() != "tpu", reason="TPU Pallas kernel")
def test_grug_tpu_paged_attention_fp32_64k():
    # Zero scores make the output the mean of visible cache values. Reverse the
    # page table so the expected logical positions differ from physical order.
    num_pages, page_size, head_dim = 1024, 64, 128
    num_queries = 129
    context = num_pages * page_size
    values = jnp.arange(context, dtype=jnp.float32).reshape(num_pages, page_size) / context
    pages = jnp.zeros((num_pages, page_size, 2, head_dim), dtype=jnp.float32)
    pages = pages.at[:, :, 1].set(values[::-1, :, None])
    q = jnp.zeros((num_queries, 1, 4, head_dim), dtype=jnp.float32)
    fn = jax.jit(partial(_attend_cached, sm_scale=head_dim**-0.5, implementation="tpu"))
    actual, _ = fn(
        q,
        pages,
        jnp.array([context], dtype=jnp.int32),
        jnp.arange(num_pages - 1, -1, -1, dtype=jnp.int32)[None],
        jnp.array([0, num_queries], dtype=jnp.int32),
        jnp.asarray(1, dtype=jnp.int32),
    )
    last_visible = np.arange(context - num_queries, context, dtype=np.float32)
    expected = np.broadcast_to((last_visible / (2 * context))[:, None, None, None], actual.shape)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.tpu
@pytest.mark.skipif(not _tpu_v3_available(), reason="v5p or v6e Pallas configuration")
@pytest.mark.parametrize(
    "width,window,offsets",
    [
        (256, None, [0, 1, 2, -1]),
        (256, None, [0, 129, 130, -1]),
        (256, 96, [0, 129, 130, -1]),
        (4, 96, [0, 1, 2, -1]),
        (32, 512, [0, 1, 2, -1]),
        (128, 96, [0, 93, 94, -1]),
    ],
)
def test_grug_tpu_v3_paged_attention_matches_dense(width, window, offsets):
    rng = np.random.default_rng(21)
    args = _PagedCase(
        q=jnp.asarray(rng.normal(size=(width, 5, 4, 128)), jnp.bfloat16),
        kv_pages=jnp.asarray(rng.normal(size=(32, 128, 10, 128)), jnp.bfloat16),
        kv_lens=jnp.array([643, 1191, -1], jnp.int32),
        page_indices=jnp.array([rng.choice(32, 16, replace=False) for _ in range(2)] + [[-1] * 16], jnp.int32),
        cu_q_lens=jnp.array(offsets, jnp.int32),
        num_seqs=jnp.array(2, jnp.int32),
    )
    scale = 128**-0.5
    attend = partial(_attend_cached, sm_scale=scale, sliding_window=window)
    actual, unchanged = jax.jit(attend)(*args)
    if width == 32:
        explicit, explicit_pages = jax.jit(partial(attend, implementation="tpu_rpa_v3"))(*args)
        np.testing.assert_array_equal(actual, explicit)
        np.testing.assert_array_equal(unchanged, explicit_pages)
    expected = _dense_reference(args, window, None, scale)
    assert actual.dtype == args.q.dtype
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), rtol=0.008, atol=2e-4)
    np.testing.assert_array_equal(actual[offsets[2] :], jnp.zeros_like(actual[offsets[2] :]))


@pytest.mark.parametrize("page_size,head_dim", [(4, 32), (128, 128)])
def test_grug_bf16_paged_attention_default_falls_back(page_size, head_dim):
    if page_size == 128 and _tpu_v3_available():
        pytest.skip("supported layout uses RPA v3 on this accelerator")
    args = _mixed_case(jnp.bfloat16)
    args = args._replace(
        q=jnp.tile(args.q, (1, 1, 1, head_dim // 32)),
        kv_pages=jnp.tile(args.kv_pages, (1, page_size // 4, 1, head_dim // 32)),
    )
    actual, _ = jax.jit(partial(_attend_cached, sm_scale=_SCALE, sliding_window=5))(*args)
    expected = _dense_reference(args, 5, None, _SCALE)
    np.testing.assert_array_equal(np.asarray(actual, np.float32), np.asarray(expected, np.float32))


def _append_destinations(args, queries):
    slots_per_page = args.kv_pages.shape[1]
    positions = jnp.concatenate(
        [jnp.arange(args.kv_lens[i] - count, args.kv_lens[i]) for i, count in enumerate(queries)]
    )
    logical_pages, slots = jnp.divmod(positions, slots_per_page)
    physical_pages = args.page_indices[np.repeat(np.arange(len(queries)), queries), logical_pages]
    destinations = physical_pages * slots_per_page + slots
    return jnp.pad(destinations, (0, args.q.shape[0] - destinations.size), constant_values=-1)


def _append_expected_pages(pages, destinations, k, v):
    physical_pages, slots = jnp.divmod(destinations, pages.shape[1])
    pages = pages.at[physical_pages, slots, 0::2].set(k[: destinations.size])
    return pages.at[physical_pages, slots, 1::2].set(v[: destinations.size])


@pytest.mark.parametrize("window", [None, 5])
def test_grug_append_uses_explicit_destinations_and_cache_dtype(window):
    args = _mixed_case(jnp.float32)
    destinations = _append_destinations(args, (3, 1)).at[:4].set(jnp.array([9, 8, 10, 15], jnp.int32))
    values = jnp.arange(8, dtype=jnp.bfloat16)[:, None, None]
    k = jnp.broadcast_to(values / 16, (8, 2, 32))
    v = jnp.broadcast_to(values + 1, k.shape)
    append = jax.jit(
        partial(ragged_paged_attention_append, sm_scale=_SCALE, sliding_window=window, implementation="reference")
    )
    actual, updated = append(args.q, args.kv_pages, args.batch_info(destinations), k=k, v=v)
    expected_pages = _append_expected_pages(args.kv_pages, destinations[:4], k, v)
    np.testing.assert_array_equal(updated, expected_pages)
    expected = _dense_reference(args._replace(kv_pages=expected_pages), window, None, _SCALE)
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.tpu
@pytest.mark.skipif(not _tpu_v3_available(), reason="v5p or v6e Pallas configuration")
@pytest.mark.parametrize("window", [None, 2048])
@pytest.mark.parametrize(
    "width,queries,heads",
    [
        (4, (1,), 5),
        (16, (1, 1, 1), 5),
        (32, (1,) * 5, 5),
        (512, (361, 82), 5),
        (2048, (2048,), 5),
        (4096, (3207,), 5),
        pytest.param(16, (1, 1, 1), 1, id="single-kv-head"),
        pytest.param(16, (1, 1, 1), 2, id="two-kv-heads"),
    ],
)
def test_grug_tpu_fused_append_updates_only_addressed_tokens(window, width, queries, heads):
    rng = np.random.default_rng(25)
    q = jnp.asarray(rng.normal(size=(width, heads, 4, 128)), jnp.bfloat16)
    k = jnp.asarray(rng.normal(size=(width, heads, 128)), jnp.bfloat16)
    v = jnp.asarray(rng.normal(size=(width, heads, 128)), jnp.bfloat16)
    page_size = 128
    pages_per_seq, first_length = (64, 6208) if heads <= 2 else (32, 2208)
    active = len(queries)
    num_pages = active * pages_per_seq
    pages = jnp.asarray(rng.normal(size=(num_pages, page_size, 2 * heads, 128)), jnp.bfloat16)
    indices = jnp.asarray(rng.permutation(num_pages).reshape(active, pages_per_seq), jnp.int32)
    if heads == 2:
        indices = indices.at[1:, :4].set(indices[0, :4])
    lengths = jnp.maximum(first_length + 31 * jnp.arange(active, dtype=jnp.int32), jnp.asarray(queries) + 127)
    offsets = jnp.asarray(np.cumsum((0, *queries)), jnp.int32)
    num_seqs = jnp.array(active, jnp.int32)
    scale = 128**-0.5
    attention = jax.jit(
        partial(
            ragged_paged_attention_append,
            sm_scale=scale,
            sliding_window=window,
            implementation="tpu_rpa_v3",
            max_fused_append_tokens=None,
        )
    )
    args = _PagedCase(q, pages, lengths, indices, offsets, num_seqs)
    destinations = _append_destinations(args, queries)
    actual, updated = attention(q, pages, args.batch_info(destinations), k=k, v=v)
    expected_pages = _append_expected_pages(pages, destinations[: sum(queries)], k, v)
    np.testing.assert_array_equal(updated, expected_pages)
    expected = _dense_reference(args._replace(kv_pages=expected_pages), window, None, scale)
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), rtol=0.008, atol=2e-4)


@pytest.mark.tpu
@pytest.mark.skipif(not _tpu_v3_available(), reason="v5p or v6e Pallas configuration")
@pytest.mark.parametrize("dtype,page_size", [(jnp.float32, 128), (jnp.bfloat16, 4)])
def test_grug_tpu_append_falls_back_for_unsupported_fused_inputs(dtype, page_size):
    args = _mixed_case(dtype)
    pages = jnp.tile(args.kv_pages, (1, page_size // 4, 1, 4))
    args = args._replace(q=jnp.tile(args.q, (1, 1, 1, 4)), kv_pages=pages.at[0].set(0))
    destinations = _append_destinations(args, (3, 1))
    k = jnp.full((8, 2, 128), 0.125, dtype)
    v = jnp.full_like(k, -0.5)
    append = jax.jit(
        partial(
            ragged_paged_attention_append,
            sm_scale=_SCALE,
            sliding_window=5,
            implementation="tpu_rpa_v3",
            max_fused_append_tokens=None,
        )
    )
    actual, updated = append(args.q, args.kv_pages, args.batch_info(destinations), k=k, v=v)
    expected_pages = _append_expected_pages(args.kv_pages, destinations[:4], k, v)
    np.testing.assert_array_equal(updated, expected_pages)
    expected = _dense_reference(args._replace(kv_pages=expected_pages), 5, None, _SCALE)
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), rtol=1e-4, atol=1e-4)


@pytest.mark.tpu
@pytest.mark.skipif(jax.devices()[0].device_kind != "TPU v5", reason="wide fused prefill requires TPU v5p")
@pytest.mark.parametrize("window", [None, 2048])
def test_grug_tpu_wide_fused_prefill_matches_separate_append(window):
    width = 16_384
    valid = width - 3
    prefix = 129
    page_size = head_dim = 128
    length = prefix + valid
    pages_per_seq = (length + page_size - 1) // page_size
    q = jax.random.normal(jax.random.key(31), (width, 2, 4, head_dim), dtype=jnp.bfloat16)
    k = jax.random.normal(jax.random.key(32), (width, 2, head_dim), dtype=jnp.bfloat16)
    v = jax.random.normal(jax.random.key(33), (width, 2, head_dim), dtype=jnp.bfloat16)
    pages = jax.random.normal(jax.random.key(34), (pages_per_seq + 2, page_size, 4, head_dim), dtype=jnp.bfloat16)
    indices = jnp.arange(pages_per_seq - 1, -1, -1, dtype=jnp.int32)[None]
    lengths = jnp.array([length], dtype=jnp.int32)
    offsets = jnp.array([0, valid], dtype=jnp.int32)
    num_seqs = jnp.int32(1)
    scale = head_dim**-0.5

    args = _PagedCase(q, pages, lengths, indices, offsets, num_seqs)
    destinations = _append_destinations(args, (valid,))
    batch_info = args.batch_info(destinations)
    append = partial(ragged_paged_attention_append, sm_scale=scale, sliding_window=window, implementation="tpu_rpa_v3")
    with use_test_devices(2) as devices:
        mesh = Mesh(np.asarray(devices), ("model",), axis_types=(AxisType.Explicit,))
        with jax.set_mesh(mesh):
            q = jax.device_put(q, NamedSharding(mesh, P(None, "model", None, None)))
            k, v = (jax.device_put(x, NamedSharding(mesh, P(None, "model", None))) for x in (k, v))
            pages = jax.device_put(pages, NamedSharding(mesh, P(None, None, "model", None)))
            fused = jax.jit(partial(append, max_fused_append_tokens=None))
            actual, actual_pages = fused(q, pages, batch_info, k=k, v=v)
            expected, expected_pages = jax.jit(append)(q, pages, batch_info, k=k, v=v)
            np.testing.assert_array_equal(actual_pages, expected_pages)
            np.testing.assert_array_equal(actual, expected)
            assert actual_pages.sharding == pages.sharding
            assert actual.sharding == q.sharding


@pytest.mark.tpu
@pytest.mark.skipif(jax.default_backend() != "tpu", reason="TPU Pallas kernel")
def test_grug_tpu_paged_attention_compacts_distinct_packed_windows():
    rng = np.random.default_rng(21)
    head_dim = 128
    num_pages = 32
    pages_per_sequence = 12
    args = _PagedCase(
        q=jnp.asarray(rng.normal(size=(8, 5, 4, head_dim)), jnp.float32),
        kv_pages=jnp.asarray(rng.normal(size=(num_pages, 128, 10, head_dim)), jnp.float32),
        kv_lens=jnp.array([643, 1191, -1], jnp.int32),
        page_indices=jnp.array(
            [rng.choice(num_pages, pages_per_sequence, replace=False) for _ in range(2)] + [[-1] * pages_per_sequence],
            jnp.int32,
        ),
        cu_q_lens=jnp.array([0, 3, 4, -1], jnp.int32),
        num_seqs=jnp.array(2, jnp.int32),
    )
    attention = jax.jit(partial(_attend_cached, sm_scale=head_dim**-0.5, sliding_window=128, implementation="tpu"))
    actual, _ = attention(*args)
    # One extra empty row makes a compact cache larger than the original.
    # Keep the active queries, physical pages and tile size identical.
    untrimmed = args._replace(
        kv_lens=jnp.pad(args.kv_lens, (0, 1), constant_values=-1),
        page_indices=jnp.pad(args.page_indices, ((0, 1), (0, 0)), constant_values=-1),
        cu_q_lens=jnp.pad(args.cu_q_lens, (0, 1), constant_values=-1),
    )
    expected, _ = attention(*untrimmed)
    np.testing.assert_array_equal(actual, expected)
