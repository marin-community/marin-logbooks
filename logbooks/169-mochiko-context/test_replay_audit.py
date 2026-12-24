# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise replay preflight on synthetic, position-identifiable training rows."""

import hashlib
import json
from dataclasses import replace

import jax.numpy as jnp
import numpy as np
import pytest
from levanter.data.text.examples import GrugLmExample

from .pool_audit import ANCHOR, Anchors
from .replay_audit import CUE, HISTORY, _copies, _verify, audit
from .replay_span import BOOST, LENGTH, PASSAGE, RECENT, Arm, plan, transform


def _row(index: int = 0) -> GrugLmExample:
    tokens = jnp.arange(1, LENGTH + 1, dtype=jnp.int32) + index * LENGTH
    return GrugLmExample.causal(tokens, eos_id=0)


def test_copies_respect_token_alignment_completion_and_recent_boundary():
    q = HISTORY + 1024
    x = np.arange(q + 3 * PASSAGE)
    x[0:PASSAGE] = x[q : q + PASSAGE]
    x[q - HISTORY : q - HISTORY + PASSAGE] = x[q : q + PASSAGE]
    x[q - 2048 : q - 2048 + CUE] = x[q : q + CUE]
    x[-PASSAGE:] = x[q : q + PASSAGE]
    assert _copies(x, q) == dict(copies=3, prior=2, recent=1, cues=3, recent_cues=2)


def test_verifier_rejects_wrong_seam_original_predictor_and_protected_history():
    row = _row()
    selected = plan(row, ())
    far, near = (transform(row, selected, arm) for arm in (Arm.FAR, Arm.NEAR))
    event = selected.events[0]
    q = event.source
    for wrong in (
        replace(far, loss_weight=far.loss_weight.at[event.far + PASSAGE - 1].set(1)),
        replace(far, loss_weight=far.loss_weight.at[q - 1].set(1).at[q + PASSAGE - 1].set(BOOST)),
        replace(far, tokens=far.tokens.at[q - RECENT].set(0)),
    ):
        with pytest.raises(ValueError, match="supervision"):
            _verify(row, selected, wrong, near, ())


def test_anchor_in_source_and_new_seam_flags_without_changing_placement():
    row = _row()
    selected = plan(row, ())
    event = selected.events[0]
    far = transform(row, selected, Arm.FAR)
    rows = [("c14q2", row)]
    source, seam = Anchors(), Anchors()
    source.add("code", "private", np.asarray(row.tokens[event.source : event.source + ANCHOR]))
    seam.add("book", "private", np.asarray(far.tokens[event.far - ANCHOR // 2 : event.far + ANCHOR // 2]))
    base, first, second = [audit(rows, anchors, ()) for anchors in (Anchors(), source, seam)]
    assert base["stream_sha256"] == first["stream_sha256"] == second["stream_sha256"]
    assert "original_evaluation_anchor" in first["failures"]
    assert "private" not in json.dumps(first)
    assert "far_evaluation_anchor" in second["failures"]
    assert second["exposure"]["far"]["added_overlap"] == 1
    assert second["exposure"]["near"]["added_overlap"] == 0
    assert second["exposure"]["original"]["touched_rows"] == 0


def test_verifier_rechecks_original_prefix_even_if_the_arm_overwrites_it():
    row = _row()
    selected = plan(row, ())
    event = selected.events[0]
    q = event.source
    for start in (event.near, q - 32):
        original = replace(row, tokens=row.tokens.at[start : start + 32].set(row.tokens[q : q + 32]))
        far, near = (transform(original, selected, arm) for arm in (Arm.FAR, Arm.NEAR))
        with pytest.raises(ValueError, match="32-token source prefix"):
            _verify(original, selected, far, near, ())


def test_overlapping_prefix_is_not_a_complete_prior_copy():
    row = _row()
    selected = plan(row, ())
    q = selected.events[0].source
    # All 31 preceding tokens match, so a 32-token match must reach into the source.
    original = replace(row, tokens=row.tokens.at[q - 31 : q + 32].set(LENGTH + 1))
    result = audit([("c14q2", original)], Anchors(), ())
    assert result["total"]["original_cues"] == 24
    assert result["total"]["events"] == len(selected.events)


def test_packed_foreign_copy_ignored_and_recent_copy_removed_before_deduplication():
    base = _row()
    start = 16_384
    packed = GrugLmExample.causal(base.tokens, segment_ids=(jnp.arange(LENGTH) >= start).astype(jnp.int32))
    q = plan(packed, ()).events[0].source
    passage = packed.tokens[q : q + PASSAGE]
    foreign = replace(packed, tokens=packed.tokens.at[:PASSAGE].set(passage))
    inside = replace(foreign, tokens=foreign.tokens.at[q - 2048 : q - 2048 + PASSAGE].set(passage))
    rows = [("c14q2/long", row) for row in (foreign, inside, inside)]
    result = audit(rows, Anchors(), ())
    code = result["domains"]["code"]
    events = len(plan(packed, ()).events)
    assert code["events"] == 3 * events - 2
    assert code["prior_cue"] == 2
    assert code["original_prior"] == code["far_recent"] == 0
    assert code["near_recent"] == code["events"]
    assert code["clean_spans"] == events
    assert code["clean_fragments"] == 2
    assert code["duplicate_spans"] == (events - 1) * 2
    assert result["exposure"]["far"]["repeated_rows"] == 1
    assert not any("duplicate_rows" in failure for failure in result["failures"])
    expected = hashlib.sha256()
    for name, row in rows:
        expected.update(json.dumps([name, LENGTH]).encode())
        expected.update(np.asarray(row.tokens, dtype="<i4"))
        expected.update((np.arange(LENGTH) >= start).astype("<i4"))
        expected.update(np.asarray(row.loss_weight, dtype="<f4"))
    assert result["stream_sha256"]["original"] == expected.hexdigest()


def test_balanced_distinct_fragments_pass_and_preserve_mass():
    rows = (("c14q0" if i % 2 else "c01q3/long", _row(i)) for i in range(64))
    result = audit(rows, Anchors(), (0,))
    assert result["passed"], result["failures"]
    for group in result["domains"].values():
        assert group["clean_fragments"] == 32
        assert group["supervised_targets"] == group["clean_spans"] * 128
        assert group["continuation_targets"] == group["clean_spans"] * 127
        assert group["same_cue_count"] == group["clean_spans"]
        assert group["dose"] == group["clean_spans"] * (128 + 2 * 129) / (32 * (LENGTH - 1))
    assert len(set(result["stream_sha256"].values())) == 3
    json.dumps(result, allow_nan=False)
