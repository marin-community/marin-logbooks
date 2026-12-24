# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json
from itertools import islice

import jax.numpy as jnp
import numpy as np
import pytest
from haliax import Axis
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import CausalLmDataset, DirectDatasetComponent
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import StepContext

from .chunk_boundary import split_history
from .pool_audit import Anchors, overlap_digest
from .repeat_audit import SEEDS, _pair, _pilot, _rows, audit

WIDTH = 65_536
LENGTH = 4 * WIDTH


def _example(offset, *, packed=False):
    tokens = np.arange(LENGTH, dtype=np.int32) + offset
    weights = np.ones(LENGTH, np.float32)
    # The final predictor before an artificial cut must still score its target.
    weights[WIDTH - 1 : WIDTH + 1] = (0.25, 0)
    ids = np.zeros(LENGTH, np.int32)
    if packed:
        ids[17:] = 1
        ids[WIDTH + 17 :] = -1
    return GrugLmExample.causal(jnp.asarray(tokens), segment_ids=jnp.asarray(ids), loss_weight=jnp.asarray(weights))


def _cut(rows):
    return [(name, split_history(row, width=WIDTH)) for name, row in rows]


def test_pair_exposure_counts_valid_predictors_and_shared_rows_without_reporting_identifiers():
    a = ("c14q1/long", _example(123456789))
    b = ("c13q3/short", _example(100, packed=True))
    c = ("c01q0", _example(400000))
    d = ("c28q1/long", _example(800000))
    anchors = Anchors()
    digest = overlap_digest("test", "sensitive-example")
    anchors.add("code", digest, np.asarray(a[1].tokens[100:164]))
    streams = [[a, b, a], [b, c, a], [d, b, c]]
    pairs = {seed: (rows, _cut(rows)) for seed, rows in zip(SEEDS, streams, strict=True)}
    result = audit(pairs, anchors, expected_rows=3)
    original = result["seeds"][262144]
    assert original["source_rows"] == {"c14q1/long": 2, "c13q3/short": 1}
    assert original["domains"]["code"]["active_weight"] == 2 * (LENGTH - 1 - 1.75)
    # A packed 64K document crossing the nominal cut never sees a 64K+1st key.
    assert original["domains"]["agent"]["after_64k_weight"] == 0
    assert original["exposure"]["after_64k_weight"] == 2 * (LENGTH - WIDTH - 2)
    assert original["exposure"]["after_128k_weight"] == 2 * (LENGTH - 2 * WIDTH - 1)
    assert original["exposure"]["after_192k_weight"] == 2 * (WIDTH - 1)
    assert original["exposure"]["repeated_rows"] == 1
    assert original["exposure"]["overlap"] == {"code": 1}
    assert result["overlap_hashes"] == [digest]
    assert result["seeds"][262146]["exposure"]["overlap_hashes"] == []
    assert result["shared_unique_rows"] == {"262144_262145": 2, "262144_262146": 1, "262145_262146": 2}
    assert result["shared_all_seeds"] == 1
    public = json.dumps(result, allow_nan=False)
    assert "sensitive-example" not in public and "123456789" not in public


def test_misaligned_streams_wrong_cuts_and_dropped_targets_fail_closed():
    row = _example(42)
    name = "c14q3"
    full = [(name, row)]
    control = split_history(row, width=WIDTH)
    dropped = dataclasses.replace(control, loss_weight=control.loss_weight.at[WIDTH - 1].set(0))
    for source, wrong, reason in (
        ("c01q1", control, "ordered"),
        (name, split_history(_example(2), width=WIDTH), "Token rows"),
        (name, dropped, "Target weights"),
        (name, split_history(row, width=WIDTH - 1), "65K cuts"),
        (name, row, "65K cuts"),
    ):
        with pytest.raises(ValueError, match=reason):
            _pair(full, [(source, wrong)], Anchors(), 1)
    with pytest.raises(ValueError, match="complete"):
        _pair(full, _cut(full), Anchors(), 2)
    anchors = Anchors()
    anchors.add("book", "sensitive-example", np.asarray(row.tokens[:64]))
    with pytest.raises(ValueError, match="hashed"):
        audit({seed: (full, _cut(full)) for seed in SEEDS}, anchors, expected_rows=1)


def test_preflight_reads_seed_specific_training_rows_in_order_from_both_real_data_transforms():
    samples = [{"input_ids": np.full(LENGTH, i, np.int32)} for i in range(1, 12)]
    source = CausalLmDataset(ListAsyncDataset(samples), Axis("position", LENGTH), eos_id=0)

    def stream(seed, arm):
        step = _pilot("d768", seed, arm)
        config = step.build_config(StepContext.for_fingerprint(step.runtime_args.keys(), step.deps))
        data = dataclasses.replace(
            config.data,
            tokenizer="passthrough",
            vocab_size=64,
            components={"c14q1": DirectDatasetComponent(datasets={"train": source})},
            train_weights=[(0, {"c14q1": 1.0})],
            mixture_block_size=8,
            shuffle=True,
            experiment_budget=None,
            target_budget=None,
        )
        return islice(_rows(dataclasses.replace(config, data=data), seed, 11676), 8)

    pairs = {seed: (stream(seed, "full"), stream(seed, "cut")) for seed in SEEDS}
    result = audit(pairs, Anchors(), expected_rows=8)
    assert result["distinct_streams"] == 3
    for value in result["seeds"].values():
        assert value["exposure"]["intact"] == 8
        assert value["stream_sha256"] != value["cut_stream_sha256"]
        assert value["source_rows"] == {"c14q1": 8}
