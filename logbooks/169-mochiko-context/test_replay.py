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

from .replay import replay_example, with_replay


def test_replay_stays_in_contiguous_segments_and_conserves_loss_per_copy():
    # Every token identifies its original position. Both 0 and 1 recur after padding.
    segments = np.repeat([0, 1, -1, 0, 1], [16_000, 4_096, 8_300, 6_400, 4_096]).astype(np.int32)
    tokens = np.arange(len(segments), dtype=np.int32)
    weights = np.linspace(0.25, 2, len(tokens), dtype=np.float32)
    weights[7_000:8_000] = 0
    example = GrugLmExample.causal(
        jnp.asarray(tokens), segment_ids=jnp.asarray(segments), loss_weight=jnp.asarray(weights)
    )
    result = replay_example(example, fraction=0.02)
    assert result.attn_mask is example.attn_mask
    original = np.asarray(example.loss_weight)
    adjusted = np.asarray(result.loss_weight)
    output = np.asarray(result.tokens)
    runs = np.flatnonzero(np.diff(np.r_[False, output != tokens, False])).reshape(-1, 2)
    assert len(runs) == 7
    assert sum(start < 16_000 for start, _ in runs) == 5
    occupied = np.zeros(len(tokens), dtype=bool)
    untouched = np.ones(len(tokens), dtype=bool)
    for start, end in runs:
        src = output[start]
        assert end - start == 64
        assert start - (src + 64) >= 4_608
        assert segments[start] >= 0 and np.all(segments[src - 1 : end + 1] == segments[start])
        np.testing.assert_array_equal(output[start:end], tokens[src : src + 64])
        for offset in (src, start):
            assert not occupied[offset - 1 : offset + 65].any()
            assert np.all(original[offset - 1 : offset + 64] > 0)
            occupied[offset : offset + 64] = True
        assert adjusted[start - 1] == adjusted[end - 1] == 0
        interior = adjusted[start : end - 1]
        assert np.all(interior > 0)
        mass = original[start - 1 : end].sum(dtype=np.float64)
        assert interior.sum(dtype=np.float64) == pytest.approx(mass, rel=1e-7)
        ratios = interior / original[start : end - 1]
        np.testing.assert_allclose(ratios, ratios[0], rtol=2e-7)
        untouched[start - 1 : end] = False
    np.testing.assert_array_equal(adjusted[untouched], original[untouched])
    np.testing.assert_array_equal(np.asarray(example.tokens), tokens)


def test_single_possible_pair_has_intact_edges_and_skips_invalid_spans():
    # One prefix token, 64 source tokens, 4,608 intervening tokens, 64 copies, one suffix token.
    tokens = jnp.arange(4_738)
    example = GrugLmExample.causal(tokens)
    result = replay_example(example, fraction=0.02)
    np.testing.assert_array_equal(result.tokens, tokens.at[4_673:4_737].set(tokens[1:65]))
    assert result.loss_weight[4_672] == result.loss_weight[4_736] == 0
    for pos in (0, 32, 64, 4_672, 4_710, 4_736):
        masked = GrugLmExample.causal(tokens, loss_weight=example.loss_weight.at[pos].set(0))
        assert replay_example(masked, fraction=0.02) is masked
    for short in (tokens[:-1], tokens[:4_096], jnp.full_like(tokens, 7)):
        row = GrugLmExample.causal(short)
        assert replay_example(row, fraction=0.02) is row


def test_training_replay_tracks_row_content_after_shuffle_and_keeps_validation_clean():
    position = Axis("position", 16_384)
    rows: list[TokenSeqDict] = []
    for row in range(5):
        tokens = np.arange(position.size, dtype=np.int32) + 1_000 * (row + 1)
        tokens[4_095] = 99
        rows.append({"input_ids": tokens})
    dataset = CausalLmDataset(ListAsyncDataset(rows), position, eos_id=99)
    config = LmDataConfig(
        components={"sample": DirectDatasetComponent(datasets={"train": dataset, "validation": dataset})},
        shuffle=True,
        mixture_start_step=12,
        mixture_block_size=4,
        num_validation_sequences={"sample": 1},
        shuffle_before_trainval_split=False,
    )
    transformed = with_replay(config, fraction=0.02)

    def batch(data, indices):
        mixture = data.train_mixture(position, BatchSchedule(2), key=jax.random.PRNGKey(19))
        assert mixture.first_readable_index() == 24
        return mixture.as_sync_dataset().get_batch(indices)

    indices = [24, 25, 26, 27]
    plain = batch(config, indices)
    changed = batch(transformed, indices)
    retried = batch(transformed, indices[::-1])
    patterns = set()
    for base, result, retry in zip(plain, changed, reversed(retried), strict=True):
        np.testing.assert_array_equal(result.tokens, retry.tokens)
        np.testing.assert_array_equal(result.loss_weight, retry.loss_weight)
        np.testing.assert_array_equal(result.tokens[:4_096], base.tokens[:4_096])
        np.testing.assert_array_equal(result.loss_weight[:4_096], base.loss_weight[:4_096])
        edits = np.flatnonzero(np.asarray(result.tokens) != np.asarray(base.tokens))
        assert len(edits) in (3 * 64, 4 * 64)
        patterns.add(tuple(edits))
    assert len(patterns) == len(indices)
    [(validation, _)] = transformed.raw_tagged_eval_sets(position)
    held_out = validation.as_sync_dataset()[0]
    np.testing.assert_array_equal(held_out.tokens, rows[-1]["input_ids"])
    np.testing.assert_array_equal(held_out.loss_weight, dataset.as_sync_dataset()[4].loss_weight)
