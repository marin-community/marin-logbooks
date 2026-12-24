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
from levanter.data.text.datasets import CausalLmDataset, DirectDatasetComponent
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import StepContext

from experiments.grug.moe_hero_ep.train import build_train_dataset

from .pool_audit import Anchors
from .repeat_audit import _pilot, _segments
from .repeat_pilots import ORIGINAL_SEED
from .return_audit import named_rows
from .tile import BATCH, BRIDGE, DISTRACTOR, LENGTH, PASSAGE, QUERY, TILE, Arm, Tile, plan, rotate, with_tiles
from .tile_audit import _check, audit, starts
from .train import DIRECT_65K


def _tokens(i):
    tokens = np.arange(LENGTH, dtype=np.int32) + (1 + i) * LENGTH
    d, p, q = LENGTH - TILE, LENGTH - TILE + DISTRACTOR, LENGTH - QUERY
    # Shared distractor match in either arm, then a novel P return and
    # one 50-token P copy. Only the first window of the copy counts.
    tokens[d + 1000 : d + 1004] = tokens[q + 100 : q + 104] = [10, 20, 30, 40]
    tokens[q : q + 4] = tokens[p + 100 : p + 104]
    tokens[q + 200 : q + 250] = tokens[p + 300 : p + 350]
    return tokens


def _labeled_targets(row):
    tokens = np.asarray(row.tokens)[1:]
    weights = np.asarray(row.loss_weight)[:-1]
    active = weights > 0
    return sorted(zip(tokens[active].tolist(), weights[active].tolist(), strict=True))


def test_tile_isolated_in_middle_of_packed_row_preserves_source_labels_and_recent_history():
    start = 110
    end = start + TILE
    ids = np.zeros(LENGTH, np.int32)
    ids[13:end] = 1
    ids[end : end + 86] = 2
    ids[end + 86 :] = -1
    x, y = _tokens(0), _tokens(1)
    row = GrugLmExample.causal(jnp.asarray(x), segment_ids=jnp.asarray(ids))
    donor = GrugLmExample.causal(jnp.asarray(y), eos_id=0)
    rows = [row, donor]
    tiles = (Tile(0, start), Tile(1, LENGTH - TILE))
    far, near = (rotate(rows, *tiles, arm=arm) for arm in (Arm.FAR, Arm.NEAR))
    d = y[LENGTH - TILE : LENGTH - TILE + DISTRACTOR]
    p = x[start + DISTRACTOR : start + DISTRACTOR + PASSAGE]
    q = end - QUERY
    np.testing.assert_array_equal(far.tokens[start : q - BRIDGE], np.r_[p, d])
    np.testing.assert_array_equal(near.tokens[start : q - BRIDGE], np.r_[d, p])
    boundaries = np.flatnonzero(np.diff(_segments(far))) + 1
    np.testing.assert_array_equal(boundaries, [13, start, end, end + 86])
    np.testing.assert_array_equal(_segments(far), _segments(near))
    np.testing.assert_array_equal(_segments(far)[end + 86 :], -1)
    for edited in (far, near):
        np.testing.assert_array_equal(edited.tokens[q - BRIDGE :], x[q - BRIDGE :])
        np.testing.assert_array_equal(edited.tokens[:start], x[:start])
        np.testing.assert_array_equal(edited.loss_weight[q - 1 : end - 1], 1)
        np.testing.assert_array_equal(edited.loss_weight[end:], row.loss_weight[end:])
        seams = np.array([start, start + DISTRACTOR, start + PASSAGE, q - BRIDGE, end])
        np.testing.assert_array_equal(np.asarray(edited.loss_weight)[seams - 1], 0)
        assert edited.loss_weight.sum() == row.loss_weight.sum()
    assert _labeled_targets(far) == _labeled_targets(near)
    assert _check(rows, *tiles, far, near) == 12
    # Equal total loss does not establish that the first target in Q is enabled.
    wrong = dataclasses.replace(far, loss_weight=far.loss_weight.at[q - 1].set(0).at[q].set(2))
    with pytest.raises(ValueError, match="Q targets"):
        _check(rows, *tiles, wrong, wrong)


def test_cycles_maximize_distinct_cells_and_skip_nonunit_or_fragmented_rows():
    base = GrugLmExample.causal(jnp.asarray(_tokens(0)), eos_id=0)
    masked = dataclasses.replace(base, loss_weight=base.loss_weight.at[-QUERY].set(0))
    fragmented = GrugLmExample.causal(base.tokens, segment_ids=jnp.arange(LENGTH) // DISTRACTOR)
    rows = [base] * 14 + [masked, fragmented]
    names = ["c14q1/long", "c14q1/short"] * 5 + ["c01q0", "c28q3"] * 3
    chosen = plan(names, rows, update=0)
    assert chosen == plan(names, rows, update=0)
    assert len(chosen.candidates) == 14
    assert len(chosen.pairs) == 8
    assert {t for t, _ in chosen.pairs} == {d for _, d in chosen.pairs}
    assert all((t.slot < 10) != (d.slot < 10) for t, d in chosen.pairs)
    assert not plan(["c14q1/long"] * BATCH, rows, update=0).pairs


def test_distant_evidence_rejects_seams_recent_matches_and_any_earlier_follower():
    tokens = np.arange(TILE, dtype=np.int32)
    q = TILE - QUERY
    # A match straddling the artificial P-D join should have no support.
    tokens[q : q + 4] = tokens[PASSAGE - 1 : PASSAGE + 3]
    # Repeat with a different nearest follower, but an older identical one.
    tokens[600:605] = tokens[q + 10 : q + 15]
    tokens[900:904] = tokens[q + 10 : q + 14]
    tokens[700:704] = tokens[q - 100 : q - 96] = tokens[q + 30 : q + 34]
    # Exclude a match whose last antecedent token is just inside 64K.
    i = q + 40 - DISTRACTOR - 3
    tokens[i : i + 4] = tokens[q + 40 : q + 44]
    assert starts(tokens, arm=Arm.FAR) == {"starts": 1, "novel": 0, "from_p": 1, "novel_from_p": 0}


def _data():
    step = _pilot("d1536", ORIGINAL_SEED, "full")
    config = step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))

    def source(offset):
        samples = [{"input_ids": _tokens(i)} for i in range(offset, offset + 17)]
        dataset = CausalLmDataset(ListAsyncDataset(samples), Axis("position", LENGTH), eos_id=0)
        return DirectDatasetComponent(datasets={"train": dataset})

    components = {"c14q1/long": source(1), "c01q0/long": source(18)}
    data = dataclasses.replace(
        config.data,
        tokenizer="passthrough",
        vocab_size=40 * LENGTH,
        components=components,
        train_weights=[(0, {name: 1.0 for name in components})],
        mixture_block_size=BATCH,
        shuffle=True,
        experiment_budget=None,
        target_budget=None,
    )
    return data, config.trainer.trainer.batch_schedule


def test_random_access_wrapped_training_matches_ordered_audit_even_on_partial_restart():
    data, schedule = _data()

    def mixture(config):
        return build_train_dataset(
            config,
            max_seq_len=LENGTH,
            batch_schedule=schedule,
            key=jax.random.PRNGKey(ORIGINAL_SEED),
        )

    origin = DIRECT_65K["d1536"][1]
    source = mixture(data)
    first = source.first_readable_index()
    names = []

    def inputs():
        for name, row in named_rows(source, schedule, origin, 2):
            names.append(name)
            yield name, row

    report = audit(inputs(), Anchors())
    assert report["passed"]
    total = report["total"]
    assert total["selected"] == 32
    assert total["q_fraction"] == QUERY / (LENGTH - 1)
    assert total["far_starts"] == 32 * 3
    assert total["far_novel"] == 32 * 2
    assert total["far_novel_from_p"] == total["near_starts"] == 32
    assert total["far_over_near_novel"] == 2
    assert report["exposure"]["original"]["after_128k"] > 0
    assert report["exposure"]["far"]["after_128k"] == report["exposure"]["near"]["after_128k"] == 0
    for arm in Arm:
        reader = mixture(with_tiles(data, arm=arm)).as_sync_dataset()
        order = [int(i) for i in np.random.default_rng(7).permutation(32)]
        results: dict[int, GrugLmExample] = {}
        for part in (order[::2], [*order[1::2], order[0]]):
            batch = reader.get_batch([first + idx for idx in part])
            results.update(zip(part, batch, strict=True))
        resumed = mixture(with_tiles(data, arm=arm)).as_sync_dataset()[first + 19]
        np.testing.assert_array_equal(resumed.tokens, results[19].tokens)
        stream = hashlib.sha256()
        for idx, name in enumerate(names):
            row = results[idx]
            stream.update(json.dumps([name, LENGTH]).encode())
            stream.update(np.asarray(row.tokens))
            stream.update(_segments(row))
            stream.update(np.asarray(row.loss_weight))
        assert stream.hexdigest() == report["stream_sha256"][arm]


def test_audit_rejects_dose_duplicates_and_new_cross_seam_anchor_without_exporting_names():
    first = GrugLmExample.causal(jnp.asarray(_tokens(0)), eos_id=0)
    second = GrugLmExample.causal(jnp.asarray(_tokens(1)), eos_id=0)
    fragmented = GrugLmExample.causal(first.tokens, segment_ids=jnp.arange(LENGTH) // DISTRACTOR)
    rows = [("c14q2", first), ("c01q2", second)] * 2 + [("c13q0", fragmented)] * 12
    join = LENGTH - TILE + DISTRACTOR
    span = np.r_[np.asarray(second.tokens[join - 32 : join]), np.asarray(first.tokens[join : join + 32])]
    anchors = Anchors()
    anchors.add("book", "hidden-document", span)
    report = audit(rows, anchors)
    assert {"insufficient_q_weight", "duplicate_rows", "duplicate_queries", "evaluation_anchor_overlap"} <= set(
        report["failures"]
    )
    assert report["exposure"]["original"]["overlap"] == 0
    assert report["exposure"]["near"]["overlap"] == 1
    public = json.dumps(report, allow_nan=False)
    assert "hidden-document" not in public and "c14q2" not in public
    with pytest.raises(ValueError, match="complete"):
        audit(rows[:12], anchors)
