# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import CausalLmDataset, DirectDatasetComponent, LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.data.text.formats import TokenSeqDict
from levanter.schedule import BatchSchedule

from .distant import DistantMatch, audit_prefix_rows, distant_predictors, reweight_example, with_distant_loss


def test_weight_only_target_after_distant_prefix_and_keep_relative_loss_mass():
    tokens = np.arange(9200, dtype=np.int32) + 100
    # A copy at lag 4096 is local. The next lag is 4097, then 8.
    for start in (0, 4096, 8193, 8201):
        tokens[start : start + 5] = [1, 2, 3, 4, 5]
    tokens[4500:4505] = [1, 2, 3, 4, 6]  # Same prefix, different target.
    tokens[4600:4605] = [7, 2, 3, 4, 5]  # Same target, different prefix.
    for start in (10, 5500):
        tokens[start : start + 5] = [8, 9, 10, 11, 12]
    weights = np.linspace(0.1, 1.5, len(tokens), dtype=np.float32)
    weights[5503] = 0
    example = GrugLmExample.causal(jnp.asarray(tokens), loss_weight=jnp.asarray(weights))
    result = reweight_example(example, factor=6)
    original = np.asarray(example.loss_weight)
    expected = original.astype(np.float64)
    expected[8196] *= 6
    expected *= original.sum(dtype=np.float64) / expected.sum()
    np.testing.assert_allclose(result.loss_weight, expected, rtol=1e-7)
    np.testing.assert_array_equal(result.tokens, tokens)
    np.testing.assert_array_equal(np.asarray(result.loss_weight) == 0, original == 0)
    total = np.asarray(result.loss_weight).sum(dtype=np.float64)
    assert total == pytest.approx(original.sum(dtype=np.float64), rel=1e-7)


def test_packed_runs_and_padding_match_a_causal_reference():
    # Segment 0 is reused across padding. A five-token match spanning a boundary cannot count.
    segments = np.repeat([0, -1, 0, 1], 7000).astype(np.int32)
    tokens = np.random.default_rng(169).integers(0, 6, len(segments), dtype=np.int32)
    expected = []
    last = {}
    start = 0
    for t, segment in enumerate(segments):
        if t and segment != segments[t - 1]:
            last.clear()
            start = t
        if segment < 0 or t < start + 4:
            continue
        gram = tuple(tokens[t - 4 : t + 1])
        if gram in last and t - last[gram] > 4096:
            expected.append(t - 1)
        last[gram] = t
    example = GrugLmExample.causal(jnp.asarray(tokens), segment_ids=jnp.asarray(segments))
    np.testing.assert_array_equal(np.sort(distant_predictors(example)), expected)


def test_intervening_fingerprint_collision_does_not_hide_a_repeat():
    tokens = np.arange(5000, dtype=np.int32) + 100
    tokens[:5] = tokens[4900:4905] = [1_000_003, 0, 2, 3, 4]
    tokens[3000:3005] = [0, 1, 2, 3, 4]
    example = GrugLmExample.causal(jnp.asarray(tokens))
    np.testing.assert_array_equal(distant_predictors(example), [4903])


def test_prefix_selection_counts_matching_and_conflicting_successors_at_the_nearest_lag():
    tokens = np.arange(36_000, dtype=np.int32) + 100
    # A lag of 16,384 is excluded, 16,385 qualifies, and a newer occurrence rules out the last copy.
    for start, successor in [(0, 5), (16_384, 6), (32_769, 7), (32_800, 8)]:
        tokens[start : start + 5] = [1, 2, 3, 4, successor]
    tokens[10:15] = tokens[-5:] = [11, 12, 13, 14, 15]
    tokens[20:24] = tokens[22_000:22_004] = [21, 22, 23, 24]
    weights = np.ones(len(tokens), dtype=np.float32)
    weights[22_003] = 0
    weights[32_772], weights[-2] = 0.5, 2
    row = GrugLmExample.causal(jnp.asarray(tokens), loss_weight=jnp.asarray(weights))
    positions = distant_predictors(row, match=DistantMatch.PREFIX)
    np.testing.assert_array_equal(np.sort(positions), [22_003, 32_772, 35_998])
    result = reweight_example(row, match=DistantMatch.PREFIX, factor=4)
    expected = np.asarray(row.loss_weight, dtype=np.float64)
    total = expected.sum()
    expected[[32_772, 35_998]] *= 4
    expected *= total / expected.sum()
    np.testing.assert_allclose(result.loss_weight, expected, rtol=1e-7)
    report = audit_prefix_rows([row], factor=4)
    assert report.scored == len(tokens) - 2
    assert report.selected == 2
    assert report.matched_successors == report.conflicting_successors == 1
    assert report.selected_weight_before == 2.5
    assert report.selected_weight_after == pytest.approx(expected[[32_772, 35_998]].sum())
    assert report.total_weight_before == total
    assert report.total_weight_after == pytest.approx(total, rel=1e-7)


def test_prefix_eligibility_ignores_the_target_and_future_but_normalization_uses_the_whole_row():
    tokens = np.arange(20_000, dtype=np.int32) + 100
    tokens[:5] = [1, 2, 3, 4, 5]
    tokens[17_000:17_005] = [1, 2, 3, 4, 6]
    original = GrugLmExample.causal(jnp.asarray(tokens))
    # Switch from a conflicting to a matching successor. This also creates a second prefix at i+1.
    tokens[17_004:] += 30_000
    tokens[17_004] = 5
    edited = GrugLmExample.causal(jnp.asarray(tokens))
    match = DistantMatch.PREFIX
    np.testing.assert_array_equal(distant_predictors(original, match=match), [17_003])
    np.testing.assert_array_equal(np.sort(distant_predictors(edited, match=match)), [17_003, 17_004])
    before, after = [reweight_example(row, match=match, factor=8).loss_weight for row in (original, edited)]
    assert before[17_003] > after[17_003]
    assert before[17_003] / before[0] == after[17_003] / after[0] == 8


def test_prefix_matching_resets_over_padding_and_reserves_a_same_document_target():
    # Only the first document is just long enough. The final document ends on the repeated prefix.
    segments = np.repeat([3, -1, 3], [16_390, 16_390, 16_389]).astype(np.int32)
    tokens = np.arange(len(segments), dtype=np.int32) + 100
    for offset in (0, 16_390, 32_780):
        tokens[offset : offset + 4] = tokens[offset + 16_385 : offset + 16_389] = [1_000_003, 0, 2, 3]
        tokens[offset + 100 : offset + 104] = [0, 1, 2, 3]  # Same fingerprint, different prefix.
    row = GrugLmExample.causal(jnp.asarray(tokens), segment_ids=jnp.asarray(segments))
    np.testing.assert_array_equal(distant_predictors(row, match=DistantMatch.PREFIX), [16_388])


def test_train_mixture_preserves_resume_order_eos_boundaries_and_validation():
    position = Axis("position", 9400)
    rows: list[TokenSeqDict] = []
    for row in range(5):
        tokens = np.arange(position.size, dtype=np.int32) + 100 * (row + 1)
        for start in (0, 4500, 9000):
            tokens[start : start + 5] = [1, 2, 3, 4, 5]
        tokens[5000] = 99
        rows.append({"input_ids": tokens})
    dataset = CausalLmDataset(ListAsyncDataset(rows), position, eos_id=99)
    component = DirectDatasetComponent(datasets={"train": dataset, "validation": dataset})
    config = LmDataConfig(
        components={"sample": component},
        shuffle=True,
        mixture_start_step=12,
        mixture_block_size=4,
        num_validation_sequences={"sample": 1},
        shuffle_before_trainval_split=False,
    )
    weighted = with_distant_loss(config, factor=4)
    schedule = BatchSchedule(2)
    indices = list(range(24, 28))

    def batch(data):
        mixture = data.train_mixture(position, schedule, key=jax.random.PRNGKey(19))
        assert mixture.first_readable_index() == indices[0]
        return mixture.as_sync_dataset().get_batch(indices)

    for base, changed in zip(batch(config), batch(weighted), strict=True):
        np.testing.assert_array_equal(changed.tokens, base.tokens)
        assert changed.attn_mask.segment_ids is not None and base.attn_mask.segment_ids is not None
        np.testing.assert_array_equal(changed.attn_mask.segment_ids[0], base.attn_mask.segment_ids[0])
        loss = np.asarray(changed.loss_weight)
        assert loss[4503] == pytest.approx(4 * loss[0])
        assert loss[9003] == loss[0]
    [(validation, _)] = weighted.raw_tagged_eval_sets(position)
    held_out = validation.as_sync_dataset()[0]
    np.testing.assert_array_equal(held_out.tokens, rows[-1]["input_ids"])
    np.testing.assert_array_equal(held_out.loss_weight, dataset.as_sync_dataset()[4].loss_weight)
