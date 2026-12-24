# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Frozen attention mass checks with explicit probability vectors and causal prefixes."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask, _fa4_cute, fa4_cute_segment_bounds
from levanter.grug.attention._fa4_cute_config import flash4_cute_kernel_config
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep import model as grug

from .sharp_mass import MassMode, SharpMass, _check_normalizers, parse_args
from .temporal_mean import DIRECT_65K, DIRECT_SAVES, PILOTS
from .testing_native import small_model

WINDOW = 8


def _dense(q, k, v, lower, valid, *, softmax_scale, q_offset, kernel_config=None):
    """CPU equivalent of the segmented kernel, including shorter query slices."""
    k, v = (jnp.repeat(x.astype(jnp.float32), q.shape[2] // x.shape[2], axis=2) for x in (k, v))
    logits = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k) * softmax_scale
    positions = jnp.arange(k.shape[1])
    causal = positions <= (jnp.arange(q.shape[1]) + q_offset)[:, None]
    selected = causal & (positions >= lower[..., None]) & valid[..., None]
    scores = jnp.where(selected[:, None], logits, -jnp.inf)
    probs = jnp.where(selected[:, None], jax.nn.softmax(scores), 0)
    out = jnp.einsum("bhqk,bkhd->bqhd", probs, v)
    return out.astype(q.dtype), jax.nn.logsumexp(scores, axis=-1)


def _inputs():
    docs = np.zeros((4, 32), np.int32)
    docs[1, :3] = -1
    docs[1, 15:] = 1
    docs[2, 13:16] = -1
    docs[2, 27:] = -1
    docs[3] = np.arange(32) // WINDOW
    rng = np.random.default_rng(175)
    q = rng.normal(size=(*docs.shape, 4, 32)).astype(np.float32)
    k = rng.normal(size=(*docs.shape, 2, 32)).astype(np.float32)
    # Basis vectors expose the effective probability of every key.
    v = np.broadcast_to(np.eye(32, dtype=np.float32)[:, None, :], k.shape).copy()
    return q, k, v, docs


def _expected(q, k, docs, sign):
    """Compute the desired probability change directly in FP64, without normalizers."""
    result = np.zeros(q.shape, np.float64)
    for b, row in enumerate(docs):
        start = 0
        for i, doc in enumerate(row):
            if i == 0 or doc != row[i - 1]:
                start = i
            if doc < 0:
                continue
            for head in range(q.shape[2]):
                scores = k[b, start : i + 1, head // 2].astype(np.float64) @ q[b, i, head] / np.sqrt(q.shape[-1])
                probs = np.exp(scores - scores.max())
                probs /= probs.sum()
                if len(probs) > WINDOW:
                    old = probs[:-WINDOW].sum()
                    squared = (probs[:-WINDOW] ** 2).sum() / (probs**2).sum()
                    if squared > old:
                        transfer = sign * 0.5 * old * min(1.0, (squared - old) / max(old, 1 / 16))
                        probs[:-WINDOW] *= (old + transfer) / old
                        probs[-WINDOW:] *= (1 - old - transfer) / (1 - old)
                result[b, i, head, start : i + 1] = probs
    return result


def _bounds(docs, width=None):
    mask = AttentionMask.causal().with_segment_ids(jnp.asarray(docs))
    return fa4_cute_segment_bounds(mask, batch_size=len(docs), seq_len=docs.shape[1], sliding_window=width)


@pytest.mark.multidevice
@pytest.mark.parametrize("mode,sign", [(MassMode.INTENSIFY, 1), (MassMode.SUPPRESS, -1), (MassMode.AUDIT, 0)])
def test_sharded_reads_preserve_region_odds_and_unchanged_rows(mode, sign):
    q, k, v, docs = _inputs()
    expected = _expected(q, k, docs, sign)
    config = flash4_cute_kernel_config(128, arch=90)
    scale = float(q.shape[-1] ** -0.5)

    def read(query, keys, values, lower, valid):
        return _fa4_cute._fa4_cute_attention_forward_sharded(
            query, keys, values, lower, valid, sm_scale=scale, kernel_config=config, context_layout="contiguous"
        )

    lower, valid = _bounds(docs)
    local, _ = _bounds(docs, width=4)
    full, _ = _dense(q, k, v, lower, valid, softmax_scale=scale, q_offset=jnp.zeros(1, jnp.int32))
    short, _ = _dense(q, k, v, local, valid, softmax_scale=scale, q_offset=jnp.zeros(1, jnp.int32))
    with use_cpu_devices(2), jax.set_mesh(mesh := compact_grug_mesh()), SharpMass(mode, WINDOW).patch(read=_dense):
        layout = NamedSharding(mesh, P(grug._BATCH_AXES, None, None, None))
        inputs = [jax.device_put(x, layout) for x in (q, k, v)]
        rows = NamedSharding(mesh, P(grug._BATCH_AXES, None))
        start, active, bounded = (jax.device_put(x, rows) for x in (lower, valid, local))
        run = jax.jit(read)
        actual = np.asarray(run(*inputs, start, active))
        np.testing.assert_array_equal(run(*inputs, bounded, active), short)
        np.testing.assert_array_equal(actual[3], full[3])
        if mode == MassMode.AUDIT:
            np.testing.assert_array_equal(actual, full)
        else:
            assert np.max(np.abs(actual - full)) > 0.01
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=5e-7)
    np.testing.assert_allclose(actual.sum(axis=-1), np.broadcast_to((docs >= 0)[..., None], actual.shape[:3]), atol=5e-7)
    assert actual.min() >= 0


def test_bfloat16_suffix_and_earlier_document_have_no_effect():
    q, k, v, docs = _inputs()
    lower, valid = _bounds(docs)
    rule = SharpMass(MassMode.INTENSIFY, WINDOW)
    args = dict(softmax_scale=float(q.shape[-1] ** -0.5), q_offset=jnp.zeros(1, jnp.int32))
    score = jax.jit(partial(rule.attend, read=_dense, **args))
    inputs = [jnp.asarray(x, jnp.bfloat16) for x in (q, k, v)]
    out = score(*inputs, lower, valid)
    native, _ = _dense(*inputs, lower=lower, valid=valid, **args)
    np.testing.assert_array_equal(out[:, :WINDOW], native[:, :WINDOW])
    np.testing.assert_array_equal(out[1, 15 : 15 + WINDOW], native[1, 15 : 15 + WINDOW])
    assert np.any(out[1, 23:28] != native[1, 23:28])
    changed = [x.at[:, :15].set(-7).at[:, 28:].set(3) for x in inputs]
    alternate = score(*changed, lower, valid)
    np.testing.assert_array_equal(out[1, 15:28], alternate[1, 15:28])


def test_audit_rejects_base_two_log_normalizers():
    config = small_model()
    _check_normalizers(config, _dense)

    def bits(*args, **kwargs):
        out, normalizer = _dense(*args, **kwargs)
        return out, normalizer / jnp.log(2.0)

    with pytest.raises(ValueError, match="normalizer"):
        _check_normalizers(config, bits)


def test_cli_keeps_mean_and_exchange_identity_with_distinct_interventions():
    size = "d1024"
    steps = [DIRECT_65K[size][1] + offset for offset in DIRECT_SAVES[size][-4:]]
    root = f"root/grug/{PILOTS[size]}/2026.12.23/checkpoints"
    argv = [
        *f"--corpus data --out scores --size {size} --stage ctx262k --checkpoint {root}/step-{steps[-1]}".split(),
        *"--qk 1.48 --log-scale 16384 .2 1 --steps".split(),
        *map(str, steps),
    ]
    identities = set()
    for mode in MassMode:
        ordinary = parse_args([*argv, "--sharp-mass", mode.value])
        exchange = parse_args(
            [*argv, "--sharp-mass", mode.value, "--sources", "code", "--length-matched-swap", "--conditions", "swapped"]
        )
        assert ordinary.source_paths == exchange.source_paths == tuple(f"{root}/step-{step}" for step in steps)
        identities.add(SharpMass(ordinary.sharp_mass).metadata()["adapter_sha256"])
    assert len(identities) == 3
    with pytest.raises(SystemExit):
        parse_args([*argv, "--sharp-mass", "audit", "--tail-slope", ".16"])
