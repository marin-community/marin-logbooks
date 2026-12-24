# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from .conditional_timing import Method, Timing, order, prepare, reduce_bits, select_pairs, summarize, workload
from .corpus import Example
from .measure import Trial


def _pair(i, *, source="book", prompt=65_200, n=240):
    example = Example(source, f"private-{i}", {}, "private-target")
    target = [i] * n
    return Trial(example, "4k", [i] * 3840, target), Trial(example, "full", [i] * prompt, target)


def test_select_after_tokenization_skips_ineligible_rows_without_truncation():
    pairs = [_pair(0, n=513), _pair(1, prompt=31_000), _pair(2, prompt=65_500)]
    pairs.extend(_pair(i) for i in range(3, 7))
    pairs.extend(_pair(i, source="code") for i in range(2))
    trials = [trial for pair in pairs for trial in pair]
    selected = select_pairs({0: trials}, ["book", "code"], 2, "ctx65k")
    assert selected == select_pairs({0: trials[::-1]}, ["book", "code"], 2, "ctx65k")
    assert {p[1].example.uid for p in selected[:2]} <= {f"private-{i}" for i in range(3, 7)}
    assert {p[1].example.uid for p in selected[2:]} == {"private-0", "private-1"}
    with pytest.raises(ValueError, match="Only 4 eligible"):
        select_pairs({0: trials}, ["book"], 5, "ctx65k")
    with pytest.raises(ValueError, match="same target"):
        select_pairs({0: [*trials[:-1], replace(trials[-1], target_ids=[0] * 240)]}, ["code"], 1, "ctx65k")


def test_timing_filters_on_the_requested_stage_and_uses_the_entire_262k_prefix():
    trials = [*_pair(1), *_pair(2, prompt=262_000), *_pair(3, prompt=251_000)]
    selected = select_pairs({0: trials}, ["book"], 1, "ctx262k")
    groups = prepare(selected, batch_tokens=16_384, devices=4, guard=0)
    stats = workload(groups)
    assert stats["full_prompt_tokens"] == 251_000
    assert stats["two_view_prompt_tokens"] == 251_000 + 3840
    assert stats["buckets"][1]["width"] == 262_144


def test_four_device_workload_counts_real_tokens_and_keeps_fixed_shapes():
    pairs = [_pair(i) for i in range(16)]
    groups = prepare(pairs, batch_tokens=16_384, devices=4, guard=0)
    stats = workload(groups)
    assert stats["documents"] == 16
    assert stats["target_tokens"] == 16 * 240
    assert stats["full_prompt_tokens"] == 16 * 65_200
    assert stats["two_view_prompt_tokens"] == 16 * (65_200 + 3840)
    short, full = stats["buckets"]
    assert (short["batches"], short["batch_size"], short["width"]) == (1, 16, 4096)
    assert (full["batches"], full["batch_size"], full["width"]) == (4, 4, 65536)
    assert all(b["conditional_query_width"] == 256 and b["padded_rows"] == 0 for b in stats["buckets"])
    assert "private-" not in json.dumps(stats)
    pairs[0][0].prompt_ids[32] += 1
    assert workload(prepare(pairs, batch_tokens=16_384, devices=4, guard=0))["packed_sha256"] != stats["packed_sha256"]


def test_pairing_survives_split_short_buckets_padding_and_guard():
    pairs = [_pair(1), _pair(2, n=300), _pair(3)]
    groups = prepare(pairs, batch_tokens=16_384, devices=4, guard=4096)
    short, longer, full = workload(groups)["buckets"]
    assert short["padded_rows"] == 14 and longer["padded_rows"] == 7
    assert short["conditional_query_width"] == longer["conditional_query_width"] == 0
    assert full["conditional_query_width"] == 512 and full["padded_rows"] == 1
    assert full["target_tokens"] == 780
    for batches in groups.values():
        for batch in batches:
            for row, (index, n) in enumerate(batch.rows):
                np.testing.assert_array_equal(batch.inputs[2][row, :n], pairs[index][1].target_ids)
                assert not batch.inputs[2][row, n:].any()


def test_reduction_aligns_views_by_document_and_restarts_prior():
    full = {1: np.array([5.0, 2.0]), 2: np.array([1.0])}
    short = {2: np.array([4.0]), 1: np.array([1.0, 3.0])}
    assert reduce_bits({"full": full}) == 8.0
    # Four bits of first-token evidence cancel the initial 2:1 odds at rate 1/4.
    probabilities = [(0.5 + 2 / 32) / 3, (0.125 + 0.25) / 2, (1 / 16 + 1) / 3]
    assert reduce_bits({"4k": short, "full": full}) == pytest.approx(-np.log2(probabilities).sum())


def test_rotating_orders_and_paired_ratios_are_independent_of_drift():
    assert set(order(i) for i in range(6)) == set(permutations(Method))
    assert all(set(order(i)[j] for i in range(3)) == set(Method) for j in range(3))
    rounds = []
    for i, values in enumerate([(1, 10, 12), (4, 5, 8), (50, 50, 100)]):
        seconds = dict(zip(Method, values, strict=True))
        rounds.append([Timing(m, seconds[m], [], 0) for m in order(i)])
    summary = summarize(rounds, target_tokens=120)[Method.CORRECTED]
    assert summary["median_seconds"] == 12
    assert summary["scored_target_tokens_per_second"] == 10
    assert summary["median_paired_ratio_vs_full"] == 2
    assert summary["median_paired_ratio_vs_two_native"] == 1.6
