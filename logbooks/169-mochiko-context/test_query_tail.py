# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.attention import AttentionMask
from levanter.grug.sharding import compact_grug_mesh

from experiments.grug.moe_hero_ep.model import Transformer, log_scaling_factor

from .analysis import read_scores
from .corpus import Example
from .measure import Trial, _record, pack, parse_args, scoring_parser
from .native import BATCH_AXES, QueryTail, inference_attention, with_query_tail
from .testing_native import small_model


@pytest.mark.parametrize(("floor", "alpha", "power"), [(16384, 0.20, 1), (5632, 0.113, 1), (65536, 0.10, 2)])
def test_tail_preserves_every_protected_query_and_continues_at_the_requested_slope(floor, alpha, power):
    cfg = dataclasses.replace(small_model(), log_scaling_n_floor=floor, log_scaling_alpha=alpha, log_scaling_power=power)
    n = jnp.arange(1, 262145, dtype=jnp.int32)[None, :]
    original = log_scaling_factor(n, floor, alpha, power)
    for slope in (-0.10, 0.0, 0.31):
        tail = QueryTail.from_config(cfg, slope)
        actual = np.asarray(jax.jit(tail.scale)(n, original))
        np.testing.assert_array_equal(actual[:, :65536], np.asarray(original[:, :65536]))
        # Reference in float64 for both doublings, including the first modified query.
        anchor = (1 + alpha * np.log(65536 / floor)) ** power
        expected = anchor + slope * np.log(np.arange(65537, 262145) / 65536)
        np.testing.assert_allclose(actual[0, 65536:], expected, rtol=3e-7, atol=1e-7)


def test_long_prompt_and_short_target_can_straddle_the_knot_inside_a_wide_padded_batch():
    args = parse_args(
        "--corpus data --out scores --size d2048 --stage ctx262k "
        "--qk 1.48 --log-scale 16384 .20 1 --tail-slope -.1".split(),
        parser=scoring_parser("test"),
    )
    config = inference_attention(small_model(), qk_mult=args.qk, log_scale=args.log_scale)
    tail = QueryTail.from_config(config, args.tail_slope)
    example = Example("book", "1", {"64k": "a", "full": "b"}, "abc")
    trials = tuple(Trial(example, condition, [1] * n, [1, 2, 3]) for condition, n in (("64k", 65535), ("full", 131071)))
    _, positions, _ = pack(trials, 2)
    visible = jnp.asarray(positions[:, :3] + 1)
    original = log_scaling_factor(visible, 16384, 0.20, 1.0)
    actual = np.asarray(tail.scale(visible, original))
    np.testing.assert_array_equal(actual[0, :2], np.asarray(original[0, :2]))
    assert actual[0, 2] < actual[0, 1]
    np.testing.assert_allclose(
        actual[1], 1 + 0.20 * np.log(4) - 0.1 * np.log(np.arange(131071, 131074) / 65536), rtol=2e-7
    )


def test_packed_query_tail_keeps_short_segments_exact_and_future_tokens_invisible():
    cfg = dataclasses.replace(
        small_model(), num_layers=3, log_scaling_n_floor=2, log_scaling_alpha=0.2, log_scaling_power=1.0
    )
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    with jax.set_mesh(mesh):
        sharding = NamedSharding(mesh, P(BATCH_AXES, None))
        ids = np.random.default_rng(169).integers(cfg.vocab_size, size=(mesh.size, 16), dtype=np.int32)
        segments = np.tile(np.array([[-1] + [0] * 10 + [1] * 5], dtype=np.int32), (mesh.size, 1))
        mask = AttentionMask.causal().with_segment_ids(jax.device_put(segments, sharding))
        model = Transformer.init(cfg, key=jax.random.key(771))
        scores = jax.jit(Transformer.logits)
        tokens = jax.device_put(ids, sharding)
        reference = np.asarray(scores(model, tokens, mask))
        adjusted = with_query_tail(model, QueryTail.from_config(cfg, 0.0, knot=5))
        actual = np.asarray(scores(adjusted, tokens, mask))
        ids[:, 9:11] = (ids[:, 9:11] + 1) % cfg.vocab_size
        altered = np.asarray(scores(adjusted, jax.device_put(ids, sharding), mask))
    # Document two is protected even though it starts at absolute position 11.
    protected = [1, 2, 3, 4, 5, 11, 12, 13, 14, 15]
    np.testing.assert_array_equal(actual[:, protected], reference[:, protected])
    assert np.max(np.abs(actual[:, 6:11] - reference[:, 6:11])) > 1e-4
    np.testing.assert_array_equal(altered[:, 1:9], actual[:, 1:9])


def test_analysis_rejects_a_silent_mix_of_tail_slopes_for_one_checkpoint(tmp_path):
    cfg = small_model()
    example = Example("book", "1", {"4k": "a", "full": "b"}, "c")
    path = tmp_path / "scores.jsonl"
    rows = []
    for condition, slope in (("4k", 0.0), ("full", 0.1)):
        trial = Trial(example, condition, [1], [2])
        row = _record(trial, np.array([-1.0]), None, False)
        row.update(dataset_hash="data", checkpoint="checkpoint", **QueryTail.from_config(cfg, slope).metadata())
        rows.append(json.dumps(row))
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="Mixed checkpoint or attention settings"):
        read_scores(path)
