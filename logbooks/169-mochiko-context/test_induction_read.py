# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace

import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding, reshard
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices
from scipy.special import expit, softmax

from experiments.grug.moe_hero_ep.model import CausalSelfAttention, ShortConv, Transformer

from .corpus import Example
from .induction_read import InductionRead, _InductionAttention
from .matched_exposure import INHERITED
from .measure import _attention_override, _record, parse_measure_args, scoring_trials
from .native import BATCH_AXES, COMPUTE_POLICY
from .prefix_swap import supplement, verified_scores
from .testing_corpus import code_tokenizer
from .testing_native import small_model

FLOOR = 4


def _extra(layer, x, wk, segments, lag):
    """FP64 enumeration. Read each allowed value using the key at its paired earlier index."""
    cfg = layer.cfg
    heads, dim = cfg.global_kv_heads, cfg.head_dim
    keys = (x @ wk)[..., : heads * dim].reshape(*x.shape[:2], heads, dim)
    keys /= np.sqrt(1e-6 + (keys**2).mean(axis=-1, keepdims=True))
    values = (x @ np.asarray(layer.w_v))[..., : heads * dim].reshape(keys.shape)
    gates = 2 * expit(x @ np.asarray(layer.attn_gate))
    out = np.zeros_like(x)
    mix = np.zeros((*x.shape[:2], 1))
    for b, row in enumerate(segments):
        start = 0
        for i, segment in enumerate(row):
            if i and segment != row[i - 1]:
                start = i
            n = i - start + 1
            if segment < 0 or n <= FLOOR:
                continue
            slots = np.arange(start + 2, i + 1)
            scores = 2 * (keys[b, i] * keys[b, slots - lag]).sum(axis=-1) / dim**0.5
            y = (softmax(scores, axis=0)[..., None] * values[b, slots]).sum(axis=0)
            v = values[b, i]
            y -= v * ((y * v).sum(axis=-1) / ((v * v).sum(axis=-1) + 1e-6))[:, None]
            merged = np.repeat(y, cfg.num_heads // heads, axis=0) * gates[b, i, :, None]
            out[b, i] = merged.reshape(-1) @ np.asarray(layer.w_o)
            mix[b, i] = 0.125 * min(np.log(n / FLOOR) / np.log(4), 1)
    return out, mix


@pytest.mark.multidevice
@pytest.mark.timeout(180)
@pytest.mark.parametrize(("lag", "heads"), [(1, 1), (2, 2)])
def test_cp4_packed_read_and_gradients_match_enumerated_value_slots(lag, heads):
    # Boundaries 8 and 24 need a predecessor from another shard. At 16 a new document begins.
    segments = np.array([[-1] + [0] * 15 + [1] * 15 + [-1]], dtype=np.int32)
    cfg = replace(small_model(), max_seq_len=32, local_kv_heads=2, global_kv_heads=heads)
    rng = np.random.default_rng(76)
    x = rng.normal(size=(1, 32, 32)).astype(np.float32)
    cotangent = rng.normal(size=x.shape).astype(np.float32)
    with use_cpu_devices(4), jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=4)):

        def param(rows, columns):
            values = rng.normal(scale=0.2, size=(rows, columns)).astype(np.float32)
            return jax.device_put(values, NamedSharding(mesh, P()))

        # Keep a nontrivial native key convolution and gate. Induction uses pre-convolution keys.
        layer = CausalSelfAttention(
            param(32, 32), param(32, 16), param(32, 16), param(32, 32), param(32, 4), ShortConv(param(4, 16), 4), cfg
        )
        mask = AttentionMask.causal().with_segment_ids(jax.device_put(segments, NamedSharding(mesh, P(BATCH_AXES))))
        bounds = fa4_cute_segment_bounds(mask, batch_size=1, seq_len=32, sliding_window=None)
        mask = mask.with_fa4_bounds(*(reshard(t, P(BATCH_AXES, "context")) for t in bounds))
        layout = NamedSharding(mesh, P(BATCH_AXES, "context", None))
        x64, wk = x.astype(np.float64), np.asarray(layer.w_k, dtype=np.float64)
        extra, mix = _extra(layer, x64, wk, segments, lag)
        weight = jax.device_put(mix.astype(np.float32), layout)
        cot = jax.device_put(cotangent, layout)

        def objective(layer, inputs, mask, weight, cot):
            rule = InductionRead(lag, FLOOR)
            wrapped = _InductionAttention(layer, rule)
            kwargs = dict(disable_rope=True, is_global=True, global_query_scale=None)
            baseline = layer(inputs, mask, **kwargs)
            result = wrapped._mix(inputs, mask, baseline)
            # Subtract the native component for an independent finite difference of the added path.
            return ((result - baseline * (1 - weight)) * cot).sum(), (baseline, result)

        step = jax.jit(jax.value_and_grad(objective, argnums=(0, 1), has_aux=True))
        (_, (base, result)), (grad, dx) = step(layer, jax.device_put(x, layout), mask, weight, cot)
        base = np.asarray(base)
        np.testing.assert_allclose(result, base + mix * (extra - base), atol=2e-6, rtol=2e-6)
        inactive = mix[..., 0] == 0
        np.testing.assert_array_equal(np.asarray(result)[inactive], base[inactive])

        def loss(inputs, projection):
            y, w = _extra(layer, inputs, projection, segments, lag)
            return (w * y * cotangent).sum()

        # Perturb only the left side of two CP seams and the learned key projection.
        perturb = np.zeros_like(x64)
        perturb[:, [6, 7, 22, 23]] = rng.normal(size=(4, 32))
        dw = rng.normal(size=wk.shape)
        eps = 1e-5
        inputs_grad = (loss(x64 + eps * perturb, wk) - loss(x64 - eps * perturb, wk)) / (2 * eps)
        key_grad = (loss(x64, wk + eps * dw) - loss(x64, wk - eps * dw)) / (2 * eps)
        np.testing.assert_allclose(np.vdot(dx, perturb), inputs_grad, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(np.vdot(grad.w_k, dw), key_grad, atol=2e-5, rtol=2e-5)


@pytest.mark.timeout(240)
def test_bf16_scan_preserves_short_rows_and_restores_native_jit_after_an_exception():
    cfg = replace(small_model(), max_seq_len=32, local_kv_heads=2, global_kv_heads=1, sliding_window=8)
    with jax.set_mesh(mesh := compact_grug_mesh()):
        model = COMPUTE_POLICY.cast_to_compute(Transformer.init(cfg, key=jax.random.key(7)))
        layout = NamedSharding(mesh, P(BATCH_AXES, None))
        segments = np.tile(np.array([[-1] + [0] * 18 + [1] * 12 + [-1]], np.int32), (mesh.size, 1))
        mask = AttentionMask.causal().with_segment_ids(jax.device_put(segments, layout))
        ids = np.random.default_rng(52).integers(cfg.vocab_size, size=segments.shape, dtype=np.int32)
        tokens = jax.device_put(ids, layout)
        run = jax.jit(Transformer.logits)
        rule = InductionRead(1, FLOOR)
        wrapped = rule.apply(model)
        baseline = run(model, tokens, mask)
        actual = run(wrapped, tokens, mask)
        np.testing.assert_array_equal(run(model, tokens[:, :FLOOR]), run(wrapped, tokens[:, :FLOOR]))
        protected = [1, 2, 3, 4, 19, 20, 21, 22]
        np.testing.assert_array_equal(actual[:, protected], baseline[:, protected])
        assert np.any(np.asarray(actual[:, 5:19]) != np.asarray(baseline[:, 5:19]))
        future = run(wrapped, tokens.at[:, 14:].set(7), mask)
        np.testing.assert_array_equal(future[:, :14], actual[:, :14])
        other = run(wrapped, tokens.at[:, :19].set(7), mask)
        np.testing.assert_array_equal(other[:, 19:31], actual[:, 19:31])
        with pytest.raises(RuntimeError, match="interrupted"):
            with rule.patch():
                np.testing.assert_array_equal(run(model, tokens, mask), actual)
                raise RuntimeError("interrupted")
        np.testing.assert_array_equal(run(model, tokens, mask), baseline)


def test_cli_preserves_the_exchange_but_rejects_cross_lag_score_pairs(tmp_path):
    options = (
        "--corpus data --size d768 --sources code --stage ctx262k --qk 1.48 "
        "--log-scale 16384 .2 1 --checkpoint native --out scores"
    ).split()
    tokenizer = code_tokenizer([])
    examples = [Example("code", c, {"64k": " z", "full": (" " + c) * 50 + " z"}, "x") for c in "ab"]
    panel = supplement(examples, tokenizer, recent="64k")

    def save(label, flags):
        args = parse_measure_args(options + flags.split())
        rule = _attention_override(args)
        digest, groups = scoring_trials(args, tokenizer, "original", examples)
        path = tmp_path / label
        with path.open("w") as out:
            for trials in groups.values():
                for trial in trials:
                    row = _record(trial, np.array([-1.0]), None, False)
                    row.update(
                        size=args.size,
                        stage=args.stage,
                        checkpoint=args.checkpoint,
                        dataset_hash=digest,
                        qk=args.qk,
                        log_scaling_n_floor=args.log_scale.n_floor,
                        log_scaling_alpha=args.log_scale.alpha,
                        log_scaling_power=args.log_scale.power,
                    )
                    if rule is not None:
                        row.update(rule.metadata())
                    out.write(json.dumps(row) + "\n")
        return path, digest

    original = "--conditions 64k full"
    swap = "--length-matched-swap --conditions swapped"
    native, _ = save("native", original)
    true, _ = save("true", original + " --induction-lag 1")
    exchange, digest = save("swapped", swap + " --induction-lag 1")
    control, control_digest = save("lag2", swap + " --induction-lag 2")
    paired = verified_scores(panel, digest, true, exchange, "64k")
    assert paired.model.attention == (*INHERITED[:-1], InductionRead(1).metadata()["adapter_sha256"])
    assert digest == control_digest
    for first, second in ((native, exchange), (true, control)):
        with pytest.raises(ValueError, match="Mixed checkpoint"):
            verified_scores(panel, digest, first, second, "64k")

    # Neither a changed global scale nor another read may silently share the induction identity.
    for extra in ("--recent-beta .125", "--qk 1.66", "--log-scale 65536 .2 1"):
        with pytest.raises(SystemExit):
            parse_measure_args([*options, "--induction-lag", "1", *extra.split()])
