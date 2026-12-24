# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import CausalLmDataset, DirectDatasetComponent, LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.data.text.formats import TokenSeqDict
from levanter.schedule import BatchSchedule
from tokenizers import Tokenizer, models

from .replay_span import LENGTH, Arm, plan, transform, with_replay_spans


def _row(tokens, segments=None, weights=None):
    ids = np.zeros_like(tokens) if segments is None else segments
    return GrugLmExample.causal(jnp.asarray(tokens), segment_ids=jnp.asarray(ids), loss_weight=weights)


def test_swapped_copies_preserve_original_targets_and_recent_tokens_in_each_document():
    tokens = np.arange(LENGTH, dtype=np.int32)
    segments = np.full_like(tokens, -1)
    ranges = [(97, 129000), (130000, LENGTH - 1)]
    for lo, end in ranges:
        segments[lo:end] = 4
    row = _row(tokens, segments)
    selected = plan(row, [])
    far, near = [transform(row, selected, arm) for arm in (Arm.FAR, Arm.NEAR)]
    weights = np.array(row.loss_weight)
    edited = np.zeros(LENGTH, dtype=bool)
    occupied = np.zeros_like(edited)
    for event in selected.events:
        q = event.source
        assert 8192 <= q - event.near <= 32768
        assert 81920 <= q - event.far <= 163840
        assert event.distractor + 128 + 4096 <= event.far
        assert any(lo < event.distractor and lo + 102400 <= q and q + 128 < end for lo, end in ranges)
        for r in (q, event.near, event.far, event.distractor):
            assert not occupied[r - 1 : r + 129].any()
            occupied[r - 1 : r + 129] = True
        for slot in (event.near, event.far):
            edited[slot : slot + 128] = True
            weights[slot - 1 : slot + 128] = 0
        weights[q - 1 : q + 127] = 3.015625
        for result, copy, distractor in ((far, event.far, event.near), (near, event.near, event.far)):
            after = np.asarray(result.tokens)
            np.testing.assert_array_equal(after[q - 4096 : q + 128], tokens[q - 4096 : q + 128])
            np.testing.assert_array_equal(after[copy : copy + 128], tokens[q : q + 128])
            np.testing.assert_array_equal(
                after[distractor : distractor + 128], tokens[event.distractor : event.distractor + 128]
            )
    for lo, end in ranges:
        assert np.any(weights[lo:end] > 1)
        assert weights[lo:end].sum() == end - lo - 1
        np.testing.assert_array_equal(np.sort(far.tokens[lo:end]), np.sort(near.tokens[lo:end]))
    for result in (far, near):
        np.testing.assert_array_equal(result.loss_weight, weights)
        np.testing.assert_array_equal(result.attn_mask.segment_ids, row.attn_mask.segment_ids)
        np.testing.assert_array_equal(np.asarray(result.tokens)[~edited], tokens[~edited])
        # Every positive-weight label is still the unaltered original token.
        active = weights[:-1] > 0
        np.testing.assert_array_equal(np.asarray(result.tokens)[1:][active], tokens[1:][active])
    np.testing.assert_array_equal(row.tokens, tokens)


def test_grid_is_independent_of_ordinary_future_labels_and_skips_specials_duplicates_and_masks():
    tokens = np.arange(LENGTH, dtype=np.int32)
    selected = plan(_row(tokens), [])
    starts = [event.source for event in selected.events]
    assert 102400 <= starts[0] < 102400 + 12288
    np.testing.assert_array_equal(np.diff(starts), 12288)
    # All post-prefix token IDs change, preserving the collision structure.
    other = tokens.copy()
    other[128:] += LENGTH
    assert plan(_row(other), []) == selected
    a, b, c, d = selected.events[:4]
    tokens[b.source : b.source + 128] = tokens[a.source : a.source + 128]
    weights = np.ones_like(tokens, dtype=np.float32)
    weights[c.source - 1] = 0.5
    weights[a.near + 127] = 0
    special = [int(tokens[d.source]), int(tokens[a.distractor]), int(tokens[a.far + 128])]
    filtered = plan(_row(tokens, weights=weights), special)
    assert [e.source for e in filtered.events] == [starts[0], *starts[4:]]
    assert filtered.counts["duplicate_source"] == 1
    for e in filtered.events:
        for r in (e.source, e.near, e.far, e.distractor):
            assert not np.isin(tokens[r - 1 : r + 129], special).any()
            assert np.all(weights[r - 1 : r + 129] == 1)
    segments = np.arange(LENGTH, dtype=np.int32) // 65536
    assert not plan(_row(tokens, segments=segments), []).events
    assert not plan(_row(np.zeros_like(tokens)), []).events


def test_prior_cue_removes_only_that_event_without_using_continuation_or_reallocating_slots():
    tokens = np.arange(LENGTH, dtype=np.int32)
    baseline = plan(_row(tokens), [])
    first, second = baseline.events[:2]
    q = first.source
    # A 31-token prefix match is admissible. The answer can change freely.
    tokens[q - 32 : q - 1] = tokens[q : q + 31]
    tokens[q + 32 : q + 128] += LENGTH
    assert plan(_row(tokens), []) == baseline
    # A complete earlier cue can abut the source. The original continuation
    # still differs, and only this one event should disappear.
    tokens[q - 1] = tokens[q + 31]
    filtered = plan(_row(tokens), [])
    assert filtered.events == baseline.events[1:]
    assert filtered.counts["prior_cue"] == 1
    after = transform(_row(tokens), filtered, Arm.FAR)
    np.testing.assert_array_equal(after.loss_weight[q - 1 : q + 127], 1)
    np.testing.assert_array_equal(after.loss_weight[second.source - 1 : second.source + 127], 3.015625)


def test_prior_cue_requires_token_alignment_and_a_complete_copy_in_this_document():
    tokens = np.arange(LENGTH, dtype="<i4")
    segments = np.ones_like(tokens)
    segments[:80] = 0
    selected = plan(_row(tokens, segments), [])
    a, b = (e.source for e in selected.events[:2])
    tokens[:32] = tokens[a : a + 32]  # previous segment
    tokens[a + 500 : a + 532] = tokens[a : a + 32]  # future
    tokens[b - 31 : b + 32] = LENGTH + 1  # overlapping the source
    raw = tokens.view(np.uint8)
    raw[4097 : 4097 + 128] = raw[4 * a : 4 * a + 128]  # unaligned
    assert plan(_row(tokens, segments), []) == selected
    tokens[3000:3032] = tokens[a : a + 32]  # aligned after the decoy
    tokens[b - 32] = LENGTH + 1
    assert plan(_row(tokens, segments), []).events == selected.events[2:]


def test_training_maps_match_preflight_after_shuffle_retries_and_resume(tmp_path):
    vocab = {f"v{i}": i for i in range(12)}
    Tokenizer(models.WordLevel(vocab=vocab)).save(str(tmp_path / "tokenizer.json"))
    position = Axis("position", LENGTH)
    rng = np.random.default_rng(169)
    samples: list[TokenSeqDict] = [{"input_ids": rng.integers(1, 12, LENGTH, dtype=np.int32)} for _ in range(6)]
    dataset = CausalLmDataset(ListAsyncDataset(samples), position, eos_id=0)
    component = DirectDatasetComponent(datasets={"train": dataset, "validation": dataset})
    data = LmDataConfig(
        tokenizer=str(tmp_path),
        components={"one": component},
        train_weights={"one": 1.0},
        shuffle=True,
        mixture_start_step=23,
        mixture_block_size=4,
        num_validation_sequences={"one": 1},
        shuffle_before_trainval_split=False,
    )
    schedule, key = BatchSchedule(2), jax.random.PRNGKey(169)
    mixture = data.train_mixture(position, schedule, key=key)
    indices = [46, 49, 47]
    baseline = mixture.as_sync_dataset().get_batch(indices)
    validation = [ds.as_sync_dataset()[0] for ds, _ in data.raw_tagged_eval_sets(position)]
    assert validation
    for arm in Arm:
        changed = with_replay_spans(data, arm=arm)
        reader = changed.train_mixture(position, schedule, key=key).as_sync_dataset()
        for row, actual in zip(baseline, reader.get_batch(indices), strict=True):
            selected = plan(row, [])
            assert 0.005 <= len(selected.events) * 386 / (LENGTH - 1) <= 0.02
            expected = transform(row, selected, arm)
            np.testing.assert_array_equal(actual.tokens, expected.tokens)
            np.testing.assert_array_equal(actual.loss_weight, expected.loss_weight)
            np.testing.assert_array_equal(actual.attn_mask.segment_ids, expected.attn_mask.segment_ids)
        resumed = changed.train_mixture(position, schedule, key=key).as_sync_dataset()[49]
        np.testing.assert_array_equal(resumed.tokens, reader[49].tokens)
        for (held, _), original in zip(changed.raw_tagged_eval_sets(position), validation, strict=True):
            val = held.as_sync_dataset()[0]
            np.testing.assert_array_equal(val.tokens, original.tokens)
            np.testing.assert_array_equal(val.loss_weight, original.loss_weight)
