# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import CausalLmDataset, DirectDatasetComponent, LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.schedule import BatchSchedule
from tokenizers import Tokenizer, models

from .relabel import Relabel, RelabelAudit, RelabelCounts, relabel_counts, relabel_example, with_relabel, word_classes


def test_swap_moves_first_predictor_mass_only_to_distant_nearest_repeats():
    classes = word_classes({"!": 0, "ĠAlice": 1, "ĠDoris": 2}, [])
    # The first gap of 4096 is local. The next two gaps are both distant.
    alice = [4, 4100, 8197, 12295]
    doris = [8, 4105, 4110, 8210]
    tokens = np.zeros(13_000, np.int32)
    tokens[alice], tokens[doris] = 1, 2
    weights = np.full(tokens.shape, 0.5, np.float32)
    weights[3], weights[7], weights[8196], weights[8210] = 1.25, 2, 0.125, 0
    row = GrugLmExample.causal(jnp.asarray(tokens), loss_weight=jnp.asarray(weights))
    swapped = relabel_example(row, mode=Relabel.SWAP, classes=classes)
    control = relabel_example(row, mode=Relabel.WEIGHT, classes=classes)

    expected = tokens.copy()
    expected[alice], expected[doris] = 2, 1
    np.testing.assert_array_equal(swapped.tokens, expected)
    np.testing.assert_array_equal(control.tokens, tokens)
    np.testing.assert_array_equal(row.tokens, tokens)
    summary = RelabelAudit()
    summary.add(row, classes)
    summary.add(row, np.zeros_like(classes))
    assert (summary.rows, summary.changed_rows, summary.changed_tokens) == (2, 1, 8)
    assert (summary.masked_first_labels, summary.distant_labels, summary.moved_weight) == (2, 4, 3.25)
    expected_weight = np.asarray(row.loss_weight).copy()
    expected_weight[[3, 7]] = 0
    expected_weight[[8196, 12294]] += 0.625
    expected_weight[[4104, 8209]] += 1
    for result in (swapped, control):
        np.testing.assert_array_equal(result.loss_weight, expected_weight)
        assert result.attn_mask is row.attn_mask
        assert np.sum(result.loss_weight) == np.sum(row.loss_weight)
    assert relabel_counts(row, swapped) == RelabelCounts(8, 2, 4, 3.25)
    assert relabel_counts(row, control) == RelabelCounts(0, 2, 4, 3.25)


def test_pairing_requires_unmasked_matching_types_within_one_contiguous_document():
    words = ["!", "ĠAlice", "ĠDoris", "Ġdoris", "Doris", "_Doris", "ĠOrder", "ĠNew2", "_Alice", "ĠALICE"]
    classes = word_classes(dict(zip(words, range(len(words)), strict=True)), special_ids=[6])
    segments = [0, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    tokens = np.zeros((len(segments), 5000), np.int32)
    tokens[:, [10, 4510]] = 1
    tokens[:, [80, 4580]] = 2
    # A segment-start mention lacks a same-document predictor. A masked repeat
    # also excludes the type even when its other two occurrences would qualify.
    tokens[2, 0], tokens[2, 10] = 1, 0
    tokens[3, 4550] = 1
    weights = np.ones_like(tokens, np.float32)
    weights[3, 4549] = 0
    weights[14, 79] = 0
    # Mismatched counts, nine mentions each, and only local nearest neighbors.
    tokens[4, 11] = 1
    tokens[5, 11:18], tokens[5, 81:88] = 1, 2
    tokens[6, 2400], tokens[6, 2500] = 1, 2
    # Case, space, underscore, a special token and a digit-bearing token.
    for index, partner in enumerate((3, 4, 5, 6, 7, 9), start=7):
        tokens[index, [80, 4580]] = partner
    # At the inclusive upper bound of eight mentions both underscore-prefixed words qualify.
    tokens[13, 10:17], tokens[13, 4510] = 8, 8
    tokens[13, 80:87], tokens[13, 4580] = 5, 5
    row = GrugLmExample.causal(
        jnp.asarray(tokens.ravel()),
        segment_ids=jnp.asarray(np.repeat(segments, 5000)),
        loss_weight=jnp.asarray(weights.ravel()),
    )
    result = relabel_example(row, mode=Relabel.SWAP, classes=classes)
    expected = tokens.copy()
    expected[0, [10, 4510, 80, 4580]] = [2, 2, 1, 1]
    expected[13, tokens[13] == 8] = 5
    expected[13, tokens[13] == 5] = 8
    np.testing.assert_array_equal(result.tokens, expected.ravel())
    expected_weights = np.asarray(row.loss_weight).copy().reshape(tokens.shape)
    expected_weights[np.ix_([0, 13], [9, 79])] = 0
    expected_weights[np.ix_([0, 13], [4509, 4579])] = 2
    np.testing.assert_array_equal(result.loss_weight, expected_weights.ravel())


def test_training_loader_respects_supervised_budget_restart_order_and_validation(tmp_path):
    vocab = {"!": 0, **{f"Ġitem{chr(97 + i // 26)}{chr(97 + i % 26)}": i + 1 for i in range(80)}}
    Tokenizer(models.WordLevel(vocab=vocab)).save(str(tmp_path / "tokenizer.json"))
    position = Axis("position", 6401)
    rows = []
    for i in range(5):
        tokens = np.zeros(position.size, np.int32)
        tokens[1:81] = tokens[5000 + i : 5080 + i] = np.arange(1, 81)
        weights = np.ones_like(tokens, dtype=np.float32)
        weights[1000:4200] = 0
        rows.append({"input_ids": tokens, "loss_weights": weights})
    dataset = CausalLmDataset(ListAsyncDataset(rows), position, eos_id=99)
    config = LmDataConfig(
        tokenizer=str(tmp_path),
        components={"tiny": DirectDatasetComponent(datasets={"train": dataset, "validation": dataset})},
        shuffle=True,
        mixture_start_step=12,
        mixture_block_size=4,
        num_validation_sequences={"tiny": 1},
        shuffle_before_trainval_split=False,
    )
    swap = with_relabel(config, mode=Relabel.SWAP)
    weight = with_relabel(config, mode=Relabel.WEIGHT)

    def batch(data, indices):
        mixture = data.train_mixture(position, BatchSchedule(2), key=jax.random.PRNGKey(19))
        assert mixture.first_readable_index() == 24
        return mixture.as_sync_dataset().get_batch(indices)

    indices = [24, 25, 26, 27]
    original, altered, weighted = (batch(data, indices) for data in (config, swap, weight))
    retried = batch(swap, indices[::-1])
    for base, result, control, retry in zip(original, altered, weighted, reversed(retried), strict=True):
        # 3200 predictions are supervised, so only 64 of 160 eligible mentions fit the budget.
        assert relabel_counts(base, result) == RelabelCounts(64, 32, 32, 32)
        np.testing.assert_array_equal(result.tokens, retry.tokens)
        np.testing.assert_array_equal(result.loss_weight, retry.loss_weight)
        np.testing.assert_array_equal(control.tokens, base.tokens)
        np.testing.assert_array_equal(control.loss_weight, result.loss_weight)
        np.testing.assert_array_equal(np.sort(result.tokens), np.sort(base.tokens))
    [(validation, _)] = swap.raw_tagged_eval_sets(position)
    held_out = validation.as_sync_dataset()[0]
    np.testing.assert_array_equal(held_out.tokens, rows[-1]["input_ids"])
    np.testing.assert_array_equal(held_out.loss_weight, dataset.as_sync_dataset()[4].loss_weight)
