# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Counterfactual prefixes, eligible returns and aggregate-only audit on synthetic rows."""

import hashlib
import json
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from levanter.data.text.examples import GrugLmExample

from .binding import CAP, GAP, LENGTH, PREFIX, audit, plan, vocabulary
from .pool_audit import ANCHOR, Anchors

VOCAB = {s: i for i, s in enumerate((".", ",", "!", ":", "ĠHill", "ĠLake", "Hill", "Lake", "_", "ing", "ĠLAKE", "Ċ"))}
TABLE = vocabulary(VOCAB, [11])
RETURN = PREFIX + GAP


def _tokens(start=0, answer=4):
    tokens = np.zeros(LENGTH, dtype=np.int32)
    tokens[start + np.array([11, 121, 135, 506])] = [4, 5, 4, 5]
    tokens[start + RETURN - 4 : start + RETURN + 1] = [3, 2, 1, 0, answer]
    return tokens


def _row(tokens, segments=None):
    segments = np.zeros_like(tokens) if segments is None else segments
    return GrugLmExample.causal(jnp.asarray(tokens), segment_ids=jnp.asarray(segments))


@pytest.mark.parametrize("answer", [4, 5])
def test_first_return_at_exact_gap_same_context_and_frequencies(answer):
    start = 73
    x = _tokens(start, answer)
    x[:start] = 4
    x[-12:] = 5
    ids = (np.arange(LENGTH) >= start).astype(np.int32)
    ids[-12:] = -1
    row = _row(x, ids)
    selected = plan(row, TABLE)
    np.testing.assert_array_equal(selected.positions, [start + RETURN - 1])
    np.testing.assert_array_equal(selected.alternatives, [9 - answer])
    changed = start + np.array([11, 121, 135, 506])
    np.testing.assert_array_equal(np.flatnonzero(selected.tokens != x), changed)
    np.testing.assert_array_equal(selected.tokens[changed], [5, 4, 5, 4])
    np.testing.assert_array_equal(np.bincount(x), np.bincount(selected.tokens))
    np.testing.assert_array_equal(row.tokens, x)


def test_prefix_does_not_announce_selected_returns_or_later_supervision():
    x = _tokens()
    row = _row(x)
    expected = plan(row, TABLE)
    for masked in (RETURN - 1, RETURN):
        actual = plan(replace(row, loss_weight=row.loss_weight.at[masked].set(0)), TABLE)
        np.testing.assert_array_equal(actual.tokens[:PREFIX], expected.tokens[:PREFIX])
        assert len(actual.positions) == int(masked == RETURN)
    for index, value in (
        (PREFIX, 5),  # foil before the target
        (RETURN - 1, 4),  # first return one input too early
        (RETURN - 12, 6),  # other spelling of the label
        (RETURN, 0),  # neither word ever returns
        (RETURN + 1, 9),  # partial word
        (RETURN + 1, 8),  # partial identifier
    ):
        edited = x.copy()
        edited[index] = value
        actual = plan(_row(edited), TABLE)
        assert len(actual.positions) == 0
        np.testing.assert_array_equal(actual.tokens[:PREFIX], expected.tokens[:PREFIX])


def test_reject_partial_or_inconsistent_prefix_words_and_unmatched_counts():
    for index, value in (
        (12, 9),  # right piece attached
        (12, 8),  # identifier continues
        (10, 11),  # special token
        (506, 0),  # unequal occurrence counts
        (512, 6),  # alternate spacing
        (PREFIX - 1, 4),  # cannot check right boundary without peeking
    ):
        x = _tokens()
        x[index] = value
        selected = plan(_row(x), TABLE)
        assert not len(selected.positions)
        np.testing.assert_array_equal(selected.tokens, x)
    x = _tokens()
    x[x == 5] = 10  # upper vs title
    assert not len(plan(_row(x), TABLE).positions)
    x = _tokens()
    x[x == 5] = 7  # bare vs space
    assert not len(plan(_row(x), TABLE).positions)
    x[x == 4] = 6  # bare matched
    assert len(plan(_row(x), TABLE).positions) == 1
    x[10] = 9
    assert not len(plan(_row(x), TABLE).positions)


def test_no_exact_cue_to_either_partner_or_cross_document_match():
    for pos in (11, 121):
        x = _tokens()
        x[pos - 4 : pos] = x[RETURN - 4 : RETURN]
        selected = plan(_row(x), TABLE)
        assert not len(selected.positions)
        assert selected.counts["supervised_whole_returns"] == 1
    x = _tokens()
    for ids in (np.arange(LENGTH) >= 1024, np.arange(LENGTH) >= RETURN):
        selected = plan(_row(x, ids.astype(np.int32)), TABLE)
        assert not len(selected.positions)


def _full_data(seed):
    # Two occurrences of each word in the prefix and a third after the gap.
    # A unique four-token query cue permits any equal-frequency permutation.
    rng = np.random.default_rng(seed)
    n = 2 * (CAP + 6)
    vocab = {".": 0, ",": 1, "!": 2}
    for i in range(n):
        vocab[f"ĠName{chr(97 + i // 26)}{chr(97 + i % 26)}"] = i + 3
    x = rng.integers(0, 2, size=LENGTH, dtype=np.int32)
    ids = np.arange(3, n + 3)
    x[4 * ids] = x[4 * ids + 4096] = ids
    x[RETURN + 8 * ids] = ids
    x[RETURN + 8 * ids - 1] = 2
    return _row(x), vocabulary(vocab, ())


def test_capped_positions_and_pairs_remain_reproducible():
    row, table = _full_data(7)
    a, b = plan(row, table), plan(row, table)
    np.testing.assert_array_equal(a.tokens, b.tokens)
    np.testing.assert_array_equal(a.positions, b.positions)
    np.testing.assert_array_equal(a.alternatives, b.alternatives)
    assert len(np.unique(a.positions)) == CAP
    answers = a.tokens[a.positions + 1]
    assert np.all(answers < a.alternatives)
    np.testing.assert_array_equal(a.tokens[4 * answers], a.alternatives)
    np.testing.assert_array_equal(a.tokens[4 * a.alternatives], answers)


def test_audit_preserves_digest_counts_distinct_queries_and_reports_only_aggregates():
    row, table = _full_data(2)
    other, _ = _full_data(17)
    rows = [("c14q2", row), ("c14q2", row), ("c01q1/long", other)]
    expected = hashlib.sha256()
    for name, item in rows:
        expected.update(json.dumps([name, LENGTH]).encode())
        expected.update(np.asarray(item.tokens, dtype="<i4"))
        expected.update(np.zeros(LENGTH, dtype="<i4"))
        expected.update(np.asarray(item.loss_weight, dtype="<f4"))
    result = audit(rows, Anchors(), table)
    assert result["stream_sha256"]["original"] == expected.hexdigest()
    assert result["total"]["distinct_decisions"] == 2 * CAP
    assert result["total"]["duplicate_decisions"] == CAP
    assert result["domains"]["code"]["distinct_fragments"] == 1
    assert result["cells"]["c01q1/long"]["distinct_decisions"] == CAP
    assert result["failures"] == ["insufficient_support"]
    anchor = Anchors()
    anchor.add("code", "private", plan(row, table).tokens[:ANCHOR])
    flagged = audit(rows, anchor, table)
    assert flagged["decisions_sha256"] == result["decisions_sha256"]
    assert flagged["stream_sha256"] == result["stream_sha256"]
    assert flagged["exposure"]["swapped"]["overlap"] == {"code": 1}
    assert flagged["exposure"]["original"]["overlap"] == {}
    assert flagged["total"]["overlap_fragments"] == 2
    assert "evaluation_overlap" in flagged["failures"]
    assert "private" not in json.dumps(flagged, allow_nan=False)


def test_both_domains_with_independent_fragments_and_full_batches_pass():
    _, table = _full_data(0)
    rows = (("c14q2" if i % 2 else "c01q1/long", _full_data(i)[0]) for i in range(32))
    report = audit(rows, Anchors(), table)
    assert report["passed"], report["failures"]
    assert report["total"]["distinct_decisions"] == 32 * CAP
    assert report["domains"]["noncode"]["distinct_fragments"] == 16
    assert report["decisions_per_batch"] == [16 * CAP, 16 * CAP]
