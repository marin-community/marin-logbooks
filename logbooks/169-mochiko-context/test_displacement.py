# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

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
from tokenizers import Tokenizer, models

from .displacement import Arm, NearWindow, displace_example, piece_table, plan, transform, with_displacement
from .displacement_audit import audit
from .pool_audit import Anchors
from .return_audit import named_rows

VOCAB = {
    text: i
    for i, text in enumerate(
        (
            ".",
            ",",
            "(",
            "]",
            "Ġ",
            "Ċ",
            "the",
            "ing",
            "ĠHill",
            "ĠFern",
            "_width",
            "Amber",
            "ĠSlate",
            "ĠSecond",
            "!",
            "<eos>",
        )
    )
}
PIECES = piece_table(VOCAB, [15])
QUERY = 108_000


def _pair(ids, query, gap, label, cue):
    p, q = query - gap, query
    ids[[p, q]] = label
    ids[[p - 1, q - 1]] = [0, 1]
    ids[[p - 63, q - 39]] = cue
    ids[[p - 64, q - 40]] = 0
    ids[[p + 1, q + 1]] = 2


def _tokens(seed=0, *, label=8, gap=16_384):
    ids = np.random.default_rng(seed).integers(0, 8, 132_000, dtype=np.int32)
    _pair(ids, QUERY, gap, label, 9)
    return ids


def _row(ids, weights=None, segments=None):
    if segments is None:
        segments = np.zeros_like(ids)
    return GrugLmExample.causal(jnp.asarray(ids), loss_weight=weights, segment_ids=jnp.asarray(segments))


@pytest.mark.parametrize("gap", [8192, 32_768])
def test_move_preserves_cue_and_all_real_mentions_with_exact_first_predictor_dose(gap):
    ids = _tokens(gap=gap)
    row = _row(ids)
    selected = plan(row, PIECES)
    (move,) = selected.moves
    assert move.query == QUERY and move.source == QUERY - gap - 96
    assert 8192 <= QUERY - (move.near + 96) <= 32768
    assert 81920 <= QUERY - (move.far + 96) <= 163840
    weights = np.asarray(row.loss_weight).copy()
    for s in (move.near, move.source, move.far):
        weights[[s - 1, s + 127]] = 0
        weights[s : s + 38] = 0.5
    weights[QUERY - 1] = 64
    for arm, slot in ((Arm.FAR, move.far), (Arm.NEAR, move.near)):
        result = transform(row, selected, arm)
        after = np.asarray(result.tokens)
        np.testing.assert_array_equal(np.bincount(after), np.bincount(ids))
        np.testing.assert_array_equal(after[QUERY - 4096 :], ids[QUERY - 4096 :])
        np.testing.assert_array_equal(np.flatnonzero(after == 8), [slot + 96, QUERY])
        np.testing.assert_array_equal(np.flatnonzero(after == 9), [slot + 33, QUERY - 39])
        np.testing.assert_array_equal(result.loss_weight, weights)
        np.testing.assert_array_equal(result.attn_mask.segment_ids, row.attn_mask.segment_ids)
        assert result.loss_weight.sum() == row.loss_weight.sum()
    np.testing.assert_array_equal(row.tokens, ids)


def test_only_boost_unambiguous_word_starts_and_intact_prior_evidence():
    ids = _tokens(label=11)
    assert plan(_row(ids), PIECES).moves
    p = QUERY - 16384
    for i, value in (
        (QUERY - 1, 7),  # suffix of a word
        (p - 1, 1),  # same preceding token
        (p - 63, 0),  # cue missing from the actual moved passage
        (QUERY - 3000, 11),  # other recent copy
    ):
        changed = ids.copy()
        changed[i] = value
        assert not plan(_row(changed), PIECES).moves
    assert not plan(_row(_tokens(label=14)), PIECES).moves
    for i in (p - 20, p - 97, QUERY - 1):
        weights = np.ones_like(ids, dtype=np.float32)
        weights[i] = 0
        assert not plan(_row(ids, weights), PIECES).moves


@pytest.mark.parametrize("gap", [4224, 65440])
def test_wider_near_band_keeps_the_entire_source_in_64k_and_outside_4k(gap):
    ids = _tokens(gap=gap)
    row = _row(ids)
    assert not plan(row, PIECES).moves
    selected = plan(row, PIECES, near_window=NearWindow.RECENT64)
    (move,) = selected.moves
    for start in (move.source, move.near):
        assert QUERY - 65536 <= start and start + 128 <= QUERY - 4096
    assert move.far + 128 <= QUERY - 65536
    passage = ids[QUERY - gap - 96 : QUERY - gap + 32]
    for arm in Arm:
        after = np.asarray(transform(row, selected, arm).tokens)
        np.testing.assert_array_equal(after[QUERY - 4096 :], ids[QUERY - 4096 :])
        assert np.count_nonzero(after[QUERY - 65536 : QUERY] == ids[QUERY]) == int(arm == Arm.NEAR)
        start = move.near if arm == Arm.NEAR else move.far
        np.testing.assert_array_equal(after[start : start + 128], passage)
    outside = _row(_tokens(gap=gap + (-1 if gap == 4224 else 1)))
    assert not plan(outside, PIECES, near_window=NearWindow.RECENT64).moves


def test_wider_band_excludes_passages_occupying_a_second_protected_query():
    ids = _tokens(gap=4224)
    # The second source lies in the first query's recent window.
    _pair(ids, QUERY + 6000, 7000, 12, 13)
    rows = [("c14q0", _row(ids))]
    narrow = audit(rows, PIECES, Anchors())
    wide = audit(rows, PIECES, Anchors(), near_window=NearWindow.RECENT64)
    assert narrow["stream_sha256"] == wide["stream_sha256"]
    assert narrow["recipe_sha256"] != wide["recipe_sha256"]
    assert narrow["total"]["targets"] == 0
    assert wide["total"]["linked_pairs"] == 2 and wide["total"]["targets"] == 1
    assert wide["total"]["near_local_copies"] == 1 and wide["total"]["far_local_copies"] == 0


def test_disjoint_queries_conserve_each_document_and_never_cross_padding_or_reused_ids():
    a, b = _tokens(2), _tokens(3, label=10)
    ids = np.r_[a, a, b]
    segments = np.repeat([5, -1, 5], len(a)).astype(np.int32)
    row = _row(ids, segments=segments)
    far = displace_example(row, pieces=PIECES, arm=Arm.FAR)
    np.testing.assert_array_equal(np.flatnonzero(far.loss_weight > 1), [QUERY - 1, 2 * len(a) + QUERY - 1])
    np.testing.assert_array_equal(far.tokens[len(a) : 2 * len(a)], a)
    for after, before in zip(np.split(far.tokens, 3), (a, a, b), strict=True):
        np.testing.assert_array_equal(np.bincount(after, minlength=16), np.bincount(before, minlength=16))
    np.testing.assert_array_equal(far.loss_weight.reshape(3, -1).sum(1), [len(a) - 1, 0, len(b) - 1])
    split = _row(a, segments=np.asarray(np.arange(len(a)) >= QUERY - 1, dtype=np.int32))
    assert not plan(split, PIECES).moves


def test_budget_uses_only_supervised_mass_and_protects_every_query():
    ids = _tokens()
    _pair(ids, 124000, 10000, 12, 13)
    row = _row(ids)
    both = plan(row, PIECES)
    assert len(both.moves) == 2
    weights = np.zeros(len(ids), np.float32)
    weights[:7000] = 1
    for move in both.moves:
        weights[move.query - 1] = 1
        for slot in (move.near, move.far, move.source):
            weights[slot - 1 : slot + 129] = 1
    masked = _row(ids, weights)
    selected = plan(masked, PIECES)
    assert len(selected.moves) == 1
    after = transform(masked, selected, Arm.FAR)
    assert after.loss_weight.sum() == weights.sum()
    assert 0 < (after.loss_weight - weights).clip(min=0).sum() <= 0.01 * weights.sum()
    report = audit([("c14q1", row)], PIECES, Anchors())
    assert report["total"]["masked_jumps"] == 12
    assert report["total"]["distinct_queries"] == 2
    assert report["total"]["far_local_copies"] == 0
    assert report["total"]["near_local_copies"] == 2


def test_audit_counts_overlaps_after_planning_and_exposes_only_aggregates():
    ids = _tokens()
    row = _row(ids)
    selected = plan(row, PIECES)
    (move,) = selected.moves
    displaced = np.asarray(transform(row, selected, Arm.FAR).tokens)
    prior = audit([("c14q2/long", row)], PIECES, Anchors())
    targets = Anchors()
    targets.add("code", "never-print-query", ids[QUERY - 63 : QUERY + 1])
    targets.add("book", "never-print-splice", displaced[move.far - 32 : move.far + 32])
    report = audit([("c14q2/long", row)], PIECES, targets)
    assert report["tokens_sha256"] == prior["tokens_sha256"]
    assert report["weights_sha256"] == prior["weights_sha256"]
    assert report["touched"]["original"]["boosted"] == 1
    assert report["added_overlap"] == {"far": 1, "near": 0}
    assert "affected_evaluation_anchors" in report["failures"]
    assert "insufficient_total_support" in report["failures"]
    assert "never-print" not in json.dumps(report, allow_nan=False)
    repeated = audit([("c13q1", row), ("c04q1", row)], PIECES, Anchors())
    assert repeated["total"]["distinct_queries"] == 1
    assert "duplicate_queries" in repeated["failures"]


def test_unchanged_overlap_inside_a_query_still_fails_preflight():
    ids = _tokens(gap=63000)
    anchors = Anchors()
    anchors.add("code", "protected", ids[QUERY - 2000 : QUERY - 1936])
    report = audit([("c14q2", _row(ids))], PIECES, anchors, near_window=NearWindow.RECENT64)
    assert not report["passed"] and "affected_evaluation_anchors" in report["failures"]
    for name in ("original", "near", "far"):
        assert report["touched"][name] == {"queries": 1, "boosted": 0, "passages": 0}
    assert report["added_overlap"] == {"far": 0, "near": 0}


@pytest.mark.parametrize("near_window,gap", [(NearWindow.ORIGINAL, 16384), (NearWindow.RECENT64, 63000)])
def test_both_training_rotations_match_preflight_after_shuffling_and_restart(tmp_path, near_window, gap):
    Tokenizer(models.WordLevel(vocab=VOCAB)).save(str(tmp_path / "tokenizer.json"))
    position = Axis("position", len(_tokens()))
    components = {}
    for i, name in enumerate(("c14q0", "c05q2")):
        samples: list[TokenSeqDict] = [{"input_ids": _tokens(10 * i + j, gap=gap)} for j in range(6)]
        dataset = CausalLmDataset(ListAsyncDataset(samples), position, eos_id=15)
        components[name] = DirectDatasetComponent(datasets={"train": dataset, "validation": dataset})
    data = LmDataConfig(
        tokenizer=str(tmp_path),
        components=components,
        train_weights={name: 0.5 for name in components},
        shuffle=True,
        mixture_start_step=23,
        mixture_block_size=4,
        num_validation_sequences={name: 1 for name in components},
        shuffle_before_trainval_split=False,
    )
    schedule, key = BatchSchedule(2), jax.random.PRNGKey(123)
    mixture = data.train_mixture(position, schedule, key=key)
    rows = named_rows(mixture, schedule, 23, 4)
    report = audit(rows, PIECES, Anchors(), near_window=near_window)
    for domain in ("code", "other"):
        group = report["domains"][domain]
        assert group["distinct_fragments"] == group["space_prefixed"] == group["both_end_at_separator"] == 4
        assert group["moved_weight"] == 4 * 63
        assert group["max_fragment_dose"] <= 0.01
    for arm in Arm:
        changed = with_displacement(data, arm=arm, near_window=near_window)
        stream = changed.train_mixture(position, schedule, key=key)
        tokens, weights = hashlib.sha256(), hashlib.sha256()
        for _, example in named_rows(stream, schedule, 23, 4):
            tokens.update(np.asarray(example.tokens))
            weights.update(np.asarray(example.loss_weight))
        assert tokens.hexdigest() == report["tokens_sha256"][arm]
        assert weights.hexdigest() == report["weights_sha256"]
        replay = changed.train_mixture(position, schedule, key=key).as_sync_dataset()
        resumed, earlier = replay[53], stream.as_sync_dataset()[53]
        np.testing.assert_array_equal(resumed.tokens, earlier.tokens)
        np.testing.assert_array_equal(resumed.loss_weight, earlier.loss_weight)
        for held, _ in changed.raw_tagged_eval_sets(position):
            validation = held.as_sync_dataset()[0]
            assert validation.loss_weight[QUERY - 1] == 1
            assert validation.tokens[QUERY - gap] == 8
