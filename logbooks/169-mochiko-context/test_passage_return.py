# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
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
from marin.execution.lazy import StepContext

from experiments.grug.moe_hero_ep.train import build_train_dataset

from . import train
from .passage_return import Arm, Match, plan, reweight_example, with_passage_return
from .pool_audit import Anchors, overlap_digest
from .return_audit import audit, named_rows

CONTROL = 80 * 1024
RETURN = 88 * 1024


def _tokens(offset=0):
    """One coherent and one dispersed cue, both just spanning the eligible window."""
    ids = np.arange(RETURN + 129, dtype=np.int32) + offset
    for start, a, b in ((CONTROL, 64, 4096), (RETURN, 8704, 8960)):
        ids[start - 527 : start - 523] = ids[a : a + 4]
        ids[start - 19 : start - 15] = ids[b : b + 4]
    return ids


def _row(ids, loss=None, segments=None):
    if segments is None:
        segments = np.zeros_like(ids)
    return GrugLmExample.causal(jnp.asarray(ids), loss_weight=loss, segment_ids=jnp.asarray(segments))


def _outcomes(ids):
    # A copy across the start of the block, one new hit from the cued passage
    # and one from elsewhere ending on the last supervised token.
    ids[RETURN - 4 : RETURN + 28] = ids[16000:16032]
    ids[RETURN + 65 : RETURN + 69] = ids[9000:9004]
    ids[-4:] = ids[12288:12292]
    return ids


def test_predictions_are_shifted_once_and_the_cues_exclude_all_assigned_labels():
    original = _row(_tokens())
    changed = _row(_outcomes(_tokens()))
    assert plan(original).pairs == plan(changed).pairs
    (pair,) = plan(original).pairs
    assert (pair.coherent, pair.dispersed) == (RETURN, CONTROL)
    for arm in Arm:
        weighted = reweight_example(changed, arm=arm)
        high = RETURN if arm == Arm.RETURN or pair.placebo_coherent else CONTROL
        expected = np.ones(len(changed.tokens), dtype=np.float32)
        expected[-1] = 0
        for p in (RETURN, CONTROL):
            expected[p : p + 128] = 1.5 if p == high else 0.5
        np.testing.assert_array_equal(weighted.loss_weight, expected)
        np.testing.assert_array_equal(weighted.tokens, changed.tokens)
        assert weighted.attn_mask is changed.attn_mask


def test_packing_preserves_pairing_and_all_segment_budgets():
    doc = _tokens()
    ids = np.r_[doc, doc, doc]
    segments = np.repeat([5, -1, 5], len(doc))
    packed = _row(ids, segments=segments)
    (one,) = plan(_row(doc)).pairs
    a, b = plan(packed).pairs
    assert a == one
    assert b.coherent == RETURN + 2 * len(doc) and b.placebo_coherent == one.placebo_coherent
    for arm in Arm:
        after = np.asarray(reweight_example(packed, arm=arm).loss_weight).reshape(3, -1)
        np.testing.assert_array_equal(after.sum(axis=1), [len(doc) - 1, 0, len(doc) - 1])
        np.testing.assert_array_equal(after[0], after[2])

    split = np.arange(len(doc)) // 65536
    assert not plan(_row(doc, segments=split)).pairs
    loss = np.ones_like(doc, dtype=np.float32)
    loss[RETURN + 7] = 0
    assert not plan(_row(doc, jnp.asarray(loss))).pairs
    loss[RETURN + 7] = 2
    assert not plan(_row(doc, jnp.asarray(loss))).pairs


def test_distinct_cues_require_nearest_matches_beyond_64k_and_respect_the_guard():
    for start in (RETURN - 19 - 65536, RETURN - 5000):
        ids = _tokens()
        ids[start : start + 4] = ids[8960:8964]
        assert not plan(_row(ids)).pairs

    ids = _tokens()
    ids[RETURN - 19 : RETURN - 14] = [32111, 8960, 8961, 8962, 8963]
    assert not plan(_row(ids)).pairs  # Last cue token inside the guard.
    ids = _tokens()
    ids[RETURN - 527 : RETURN - 523] = np.arange(RETURN - 527, RETURN - 523)
    ids[RETURN - 34 : RETURN - 30] = ids[8704:8708]
    assert not plan(_row(ids)).pairs  # Fifteen apart.
    ids[RETURN - 35 : RETURN - 30] = [8704, 8705, 8706, 8707, 48763]
    assert len(plan(_row(ids)).pairs) == 1


def test_one_long_copy_cannot_trigger_a_return_or_count_as_many_new_hits():
    ids = _tokens()
    ids[RETURN - 527 : RETURN - 15] = ids[8704:9216]
    assert not plan(_row(ids)).pairs
    ids = _outcomes(_tokens())
    # A recent duplicate of the preceding four-gram hides the beginning
    # of the run. It still cannot restart at the first supervised token.
    ids[40000:40004] = ids[RETURN : RETURN + 4]
    evidence = plan(_row(ids))
    assert RETURN + 1 in evidence.hits
    assert RETURN + 1 not in evidence.onsets


def test_matching_requires_equal_cue_counts_and_the_same_age_band():
    ids = _tokens()
    loss = np.zeros_like(ids, dtype=np.float32)
    loss[RETURN : RETURN + 128] = loss[CONTROL : CONTROL + 128] = 1
    ids[CONTROL - 250 : CONTROL - 246] = ids[8192:8196]
    result = plan(_row(ids, jnp.asarray(loss)))
    assert (result.eligible_coherent, result.eligible_dispersed) == (1, 1)
    assert not result.pairs

    ids = np.insert(_tokens(), CONTROL + 128, np.arange(100000, 116384, dtype=np.int32))
    result = plan(_row(ids))
    assert (result.eligible_coherent, result.eligible_dispersed) == (1, 1)
    assert not result.pairs


def _density_row(counts, *, seed=0, answers=False, unequal=False):
    # Exactly eight non-overlapping opportunities at the same age and residue.
    starts = 74240 + 768 * np.arange(len(counts))
    ids = np.arange(starts[-1] + 129, dtype=np.int32) + seed * 100000
    loss = np.zeros_like(ids, dtype=np.float32)
    for i, (p, n) in enumerate(zip(starts, counts, strict=True)):
        loss[p : p + 128] = 1
        for j in range(n):
            old = 128 + 128 * i + 16 * j + 2048 * (j % 2)
            t = p - 500 + 40 * j
            ids[t : t + 4] = ids[old : old + 4]
    high = starts[0]
    if unequal:
        loss[high] = 2
    ids[4000:4004] = ids[2000:2004]
    if answers:
        # Ongoing copy, a non-nearest old fifth token, a new fifth token,
        # then a start with no supervised follower in the block.
        ids[high - 3 : high + 6] = ids[8000:8009]
        ids[high + 10 : high + 15] = ids[2000:2005]
        ids[high + 60 : high + 64] = ids[6000:6004]
        ids[high + 125 : high + 129] = ids[7000:7004]
    return _row(ids, jnp.asarray(loss))


def test_density_pairs_extremes_without_using_their_answers():
    counts = (4, 1, 2, 1, 3, 2, 1, 0)
    before = plan(_density_row(counts), match=Match.DENSITY)
    after = plan(_density_row(counts, answers=True), match=Match.DENSITY)
    assert before.pairs == after.pairs
    (pair,) = before.pairs
    assert (pair.coherent, pair.dispersed) == (74240, 74240 + 768 * 7)
    assert not plan(_density_row(counts, unequal=True), match=Match.DENSITY).pairs
    # No lower count, or the densest eligible cue has only a single start.
    for unsupported in ((2,) * 8, (1, 0, 0, 0, 0, 0, 0, 0)):
        assert not plan(_density_row(unsupported), match=Match.DENSITY).pairs


def test_density_enrichment_only_credits_unseen_followers_and_accounts_for_placebo():
    rows = [("c28q1/long", _density_row((4, 1, 2, 1, 3, 2, 1, 0), seed=i, answers=True)) for i in range(8)]
    region = audit(rows, Anchors())
    dense = audit(rows, Anchors(), match=Match.DENSITY)
    assert dense["stream_sha256"] == region["stream_sha256"]
    assert dense["recipe_sha256"] != region["recipe_sha256"]
    stats = dense["domains"]["code"]
    assert stats["pairs"] == 8
    assert stats["return_cue_starts"] == 8 * 4 and stats["sparse_cue_starts"] == 0
    assert stats["return_new"] == 8 * 3 and stats["return_continuing"] == 8 * 3
    assert stats["return_with_follower"] == 8 * 2 and stats["return_novel"] == 8
    assert stats["dose"] == 64 / (8 * 128)
    flips = stats["placebo_flips"]
    assert 0 < flips < 8
    assert stats["novel_ratio"] == pytest.approx(8 / (8 - flips))
    assert stats["novel_per_block_difference"] == flips / 8


def test_training_density_pilots_reproduce_the_audited_stream_and_both_weight_digests():
    # Pack each long document behind a short segment. Only the first cell has a dense cue.
    components = {}
    for name, counts in (("c01q0", (4, 1, 2, 1, 3, 2, 1, 0)), ("c14q2", (2,) * 8)):
        rows: list[TokenSeqDict] = []
        for seed in range(10):
            row = _density_row(counts, seed=seed, answers=True)
            tokens = np.concatenate((np.array([seed, -7], dtype=np.int32), row.tokens))
            rows.append({"input_ids": tokens, "loss_weights": np.pad(row.loss_weight, (2, 0))})
        position = Axis("position", len(tokens))
        source = CausalLmDataset(ListAsyncDataset(rows), position, eos_id=-7)
        components[name] = DirectDatasetComponent(datasets={"train": source})

    def stream(arm):
        step = train.pilot(
            "d1024",
            phase="262k",
            from_direct_65k=True,
            attention=train.Attention.INHERIT,
            mix=train.LongMix(16.0),
            updates=64,
            at_update=(8, 16, 32),
            return_density=arm,
            version="2026.12.23",
            wandb_mode="offline",
        )
        config = step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))
        data = dataclasses.replace(
            config.data,
            components=components,
            train_weights={name: 0.5 for name in components},
            shuffle=True,
            target_budget=10,
            experiment_budget=8,
            mixture_block_size=8,
        )
        schedule = config.trainer.trainer.batch_schedule
        mixture = build_train_dataset(
            data, max_seq_len=position.size, batch_schedule=schedule, key=jax.random.PRNGKey(config.trainer.data_seed)
        )
        return named_rows(mixture, schedule, origin=31064, updates=2)

    original = list(stream(None))
    report = audit(original, Anchors(), match=Match.DENSITY)
    assert 0 < report["total"]["changed_rows"] < len(original)
    assert len(set(report["weights_sha256"].values())) == 2
    for arm in Arm:
        digest = hashlib.sha256()
        for (name, row), (expected_name, before) in zip(stream(arm), original, strict=True):
            assert name == expected_name
            np.testing.assert_array_equal(row.tokens, before.tokens)
            np.testing.assert_array_equal(row.attn_mask.segment_ids, before.attn_mask.segment_ids)
            digest.update(np.ascontiguousarray(row.loss_weight, dtype="<f4"))
        assert digest.hexdigest() == report["weights_sha256"][arm]


def test_audit_compares_the_same_dose_and_only_counts_new_starts():
    rows = [("c14q3/long", _row(_outcomes(_tokens(i * 100000)))) for i in range(8)]
    rows.append(("c13q0", _row(np.arange(65536, dtype=np.int32))))
    rows.append(("c04q0/short", _row(np.arange(65536, dtype=np.int32))))
    anchor = Anchors()
    uid = overlap_digest("synthetic", "example")
    # Exactly one target token falls inside a boosted block. A second
    # anchor ends immediately before the block and receives no boost.
    ids = np.asarray(rows[0][1].tokens)
    anchor.add("code", uid, ids[RETURN - 62 : RETURN + 2])
    outside = overlap_digest("synthetic", "outside")
    anchor.add("code", outside, ids[RETURN - 63 : RETURN + 1])
    report = audit(rows, anchor)
    code = report["domains"]["code"]
    assert 0 < code["placebo_flips"] < 8
    assert code["return_new"] == 16 and code["return_same_passage"] == 8
    assert code["return_continuing"] == 8 * 24
    assert code["dispersed_new"] == 0
    assert code["placebo_new"] == 2 * (8 - code["placebo_flips"])
    assert code["new_per_block_difference"] == pytest.approx(2 * code["placebo_flips"] / 8)
    assert code["dose"] == pytest.approx(64 / (len(ids) - 1))
    assert report["total"]["moved_weight"] == 8 * 64
    assert report["domains"]["other"]["new_ratio"] is None
    assert report["domains"]["agent"]["pairs"] == 0
    assert report["exposure"]["overlap_hashes"] == sorted([uid, outside])
    assert report["boosted_overlap_hashes"]["return"] == [uid]
    assert report["weights_sha256"]["return"] != report["weights_sha256"]["placebo"]
    assert audit(rows, anchor)["fingerprint"] == report["fingerprint"]
    assert audit(reversed(rows), anchor)["fingerprint"] != report["fingerprint"]
    assert json.loads(json.dumps(report, allow_nan=False))["total"]["rows"] == len(rows)
    anchor.add("code", "plain-id", ids[RETURN - 62 : RETURN + 2])
    with pytest.raises(ValueError, match="hashed evaluation identities"):
        audit(rows[:1], anchor)


def test_dataset_matches_the_assigned_stream_after_handoff_and_keeps_validation_unchanged():
    position = Axis("position", len(_tokens()))
    components = {}
    names = ["c01q0", "c14q2"]
    for i, name in enumerate(names):
        rows: list[TokenSeqDict] = [{"input_ids": _tokens(1000000 * i + j)} for j in range(5)]
        source = CausalLmDataset(ListAsyncDataset(rows), position, eos_id=-7)
        components[name] = DirectDatasetComponent(datasets={"train": source, "validation": source})
    data = LmDataConfig(
        components=components,
        train_weights={name: 0.5 for name in names},
        shuffle=True,
        mixture_start_step=12,
        mixture_block_size=4,
        num_validation_sequences={name: 1 for name in names},
        shuffle_before_trainval_split=False,
    )
    schedule = BatchSchedule(2)
    key = jax.random.PRNGKey(19)
    base = data.train_mixture(position, schedule, key=key)
    reference = base.as_sync_dataset().get_batch(list(range(24, 34)))
    for arm in Arm:
        weighted = with_passage_return(data, arm=arm)
        mixture = weighted.train_mixture(position, schedule, key=key)
        tagged = named_rows(mixture, schedule, origin=12, updates=5)
        for (name, row), original in zip(tagged, reference, strict=True):
            assert name == names[int(original.tokens[0]) // 1000000]
            np.testing.assert_array_equal(row.tokens, original.tokens)
            expected = reweight_example(original, arm=arm)
            np.testing.assert_array_equal(row.loss_weight, expected.loss_weight)
            assert row.loss_weight[RETURN] != 1.0
        for validation, _ in weighted.raw_tagged_eval_sets(position):
            held = validation.as_sync_dataset()[0]
            assert held.loss_weight[RETURN] == held.loss_weight[CONTROL] == 1.0
