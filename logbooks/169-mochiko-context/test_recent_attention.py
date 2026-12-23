# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding, reshard
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask, fa4_cute_segment_bounds
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer, _global_query_scale

from .analysis import read_scores
from .corpus import Example
from .measure import Trial, _record, parse_measure_args
from .native import BATCH_AXES, COMPUTE_POLICY
from .recent_attention import FLOORS, RecentBlend


@pytest.fixture(scope="module")
def packed():
    cfg = GrugModelConfig(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=16,
        shared_expert_intermediate_dim=16,
        num_experts=4,
        num_experts_per_token=2,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        local_kv_heads=2,
        global_kv_heads=1,
        head_dim=8,
        max_seq_len=32,
        sliding_window=6,
        global_every=2,
        initializer_std=0.1,
        qk_mult=1.48,
        qk_mult_long_scale=1.07,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.2,
        log_scaling_power=1.0,
        sconv=True,
        rope_fused=True,
        attention_implementation="reference",
        moe_implementation="scatter",
    )
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        layout = NamedSharding(mesh, P(BATCH_AXES, None))
        segments = np.tile(np.array([[-1] + [0] * 20 + [1] * 9 + [-1] * 2], dtype=np.int32), (mesh.size, 1))
        tokens = np.random.default_rng(741).integers(cfg.vocab_size, size=segments.shape, dtype=np.int32)
        model = Transformer.init(cfg, key=jax.random.key(63))
        mask = AttentionMask.causal().with_segment_ids(jax.device_put(segments, layout))
        return mesh, model, jax.device_put(tokens, layout), mask


@jax.jit
def _attend(layer, x, mask, global_layer, scale):
    return layer(x, mask, disable_rope=global_layer, is_global=global_layer, global_query_scale=scale)


@pytest.mark.timeout(180)
def test_blend_matches_independent_window_masks_with_the_original_global_query_scale(packed):
    mesh, model, tokens, mask = packed
    cfg = model.config
    blend = RecentBlend(-0.375, floor=4, window=3)
    with jax.set_mesh(mesh):

        def window(width):
            bounds = fa4_cute_segment_bounds(mask, batch_size=mesh.size, seq_len=tokens.shape[1], sliding_window=width)
            return mask.with_fa4_bounds(*(reshard(x, P(BATCH_AXES, None)) for x in bounds))

        full = window(None)
        scale = _global_query_scale(cfg, *full.fa4_bounds)
        x = jax.random.normal(jax.random.key(4), (*tokens.shape, cfg.hidden_dim))
        x = reshard(x, P(BATCH_AXES, None, None))
        mixed = blend.apply(model)
        original = model.stacked_blocks.get_layer(-1).attn
        wrapped = mixed.stacked_blocks.get_layer(-1).attn
        baseline = np.asarray(_attend(original, x, full, True, scale))
        recent = np.asarray(_attend(original, x, window(3), True, scale))
        result = np.asarray(_attend(wrapped, x, full, True, scale))
        n = np.r_[1, 1:21, 1:10, 1, 1]
        weights = -0.375 * np.clip(np.log(n / 4) / np.log(4), 0, 1)
        expected = baseline + weights[:, None] * (recent - baseline)
        np.testing.assert_allclose(result, expected, atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(result[:, n <= 4], baseline[:, n <= 4])
        assert np.any(result[:, n >= 16] != baseline[:, n >= 16])
        # The local attention window itself exceeds the floor. It must never mix.
        local = window(cfg.sliding_window)
        np.testing.assert_array_equal(
            _attend(wrapped, x, local, False, scale), _attend(original, x, local, False, scale)
        )


@pytest.mark.timeout(180)
def test_bf16_logits_preserve_short_histories_document_resets_and_causality(packed):
    mesh, model, tokens, mask = packed
    scores = jax.jit(Transformer.logits)
    with jax.set_mesh(mesh):
        base = COMPUTE_POLICY.cast_to_compute(model)
        off = RecentBlend(0, floor=4, window=3).apply(base)
        mixed = RecentBlend(0.5, floor=4, window=3).apply(base)
        before = np.asarray(scores(base, tokens, mask))
        np.testing.assert_array_equal(scores(off, tokens, mask), before)
        short = tokens[:, :4]
        np.testing.assert_array_equal(scores(base, short), scores(mixed, short))
        result = np.asarray(scores(mixed, tokens, mask))
        protected = [1, 2, 3, 4, 21, 22, 23, 24]
        np.testing.assert_array_equal(result[:, protected], before[:, protected])
        assert np.any(result[:, 5:21] != before[:, 5:21])
        changed = np.asarray(scores(mixed, tokens.at[:, 16:].set(5), mask))
        np.testing.assert_array_equal(changed[:, :16], result[:, :16])
        other = np.asarray(scores(mixed, tokens.at[:, :21].set(7), mask))
        np.testing.assert_array_equal(other[:, 21:30], result[:, 21:30])


def test_scores_bind_the_stage_and_mixture_across_true_and_swapped_prompts(tmp_path):
    options = "--corpus data --out scores --size d1024 --sources book code --conditions full swapped".split()
    args = parse_measure_args(options + "--stage ctx65k --qk 1.48 --log-scale 16384 .20 1 --recent-beta -.125".split())
    early = RecentBlend(args.recent_beta, FLOORS[args.stage])
    late = RecentBlend(args.recent_beta, FLOORS["ctx262k"])
    assert (early.floor, late.floor, early.window) == (16_384, 65_536, 4_096)
    assert RecentBlend(0.0, early.floor).metadata() == {}
    ex = Example("book", "a", {"full": "abc", "swapped": "bbc"}, "d")
    rows = []
    for condition, recipe in zip(args.conditions, (early, late), strict=True):
        row = _record(Trial(ex, condition, [1, 2, 3], [4]), np.array([-1.0]), None, True)
        row.update(checkpoint="test", dataset_hash="data", **recipe.metadata())
        rows.append(json.dumps(row))
    path = tmp_path / "scores.jsonl"
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="Mixed checkpoint or attention settings"):
        read_scores(path)
