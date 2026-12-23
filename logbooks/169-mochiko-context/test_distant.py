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

from .distant import distant_predictors, reweight_example, with_distant_loss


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
