# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic CPU checks for the companion .401 analysis."""

import numpy as np
from expert_cohorts import EXPERT_BYTES, counts, evaluate, metrics, partitions


def test_locality_saves_weights_but_can_double_rank_skew():
    # Each prompt uses one disjoint expert on a different rank.
    windows = np.repeat([0, 1], 8).reshape(16, 1, 1, 1)
    arms = partitions(np.random.default_rng(17))
    same = counts(windows, arms["same"], 2)
    balanced = counts(windows, arms["balanced"], 2)
    expected_same = [2 * EXPERT_BYTES, EXPERT_BYTES, EXPERT_BYTES, EXPERT_BYTES, 2, 2]
    np.testing.assert_array_equal(metrics(same, 2)[0], expected_same)
    expected = [4 * EXPERT_BYTES, EXPERT_BYTES, EXPERT_BYTES, EXPERT_BYTES, 1, 1]
    np.testing.assert_array_equal(metrics(balanced, 2), np.tile(expected, (len(balanced), 1)))


def test_alternating_straggler_and_repeated_experts_across_positions():
    # Each layer sends all assignments to one rank, alternating across layers.
    windows = np.broadcast_to([[0, 1], [2, 3]], (16, 3, 2, 2))
    arms = partitions(np.random.default_rng(19))
    for order in arms.values():
        histogram = counts(windows, order, 4)
        np.testing.assert_array_equal(histogram.sum(axis=(1, 2)), np.full((len(order), 4), 48))
        expected = [8 * EXPERT_BYTES, 2 * EXPERT_BYTES, 2 * EXPERT_BYTES, 4 * EXPERT_BYTES, 1, 2]
        np.testing.assert_array_equal(metrics(histogram, 2), np.tile(expected, (len(order), 1)))


def test_shuffle_conserves_every_response_and_route_at_matching_depth():
    rng = np.random.default_rng(42)
    routes = rng.integers(0, 24, size=(16, 5, 3, 2), dtype=np.uint16)
    windows = routes[:, 2:5]
    for order in partitions(rng).values():
        histogram = counts(windows, order, 24)
        for assignment, result in zip(order, histogram, strict=True):
            np.testing.assert_array_equal(np.sort(assignment.ravel()), np.arange(16))
            for rows, engine in zip(assignment, result, strict=True):
                for layer, observed in enumerate(engine):
                    expected = np.bincount(windows[rows, :, layer].ravel(), minlength=24)
                    np.testing.assert_array_equal(observed, expected)


def test_summary_excludes_prefill_and_weights_by_eligible_depth():
    # A one-layer synthetic archive with a distinct prefill signature.
    routes = np.zeros((16, 16384, 1, 1), dtype=np.uint16)
    routes[:, 0, 0, 0] = np.arange(16)
    routes[:, 1:65, 0, 0] = np.tile(np.arange(8), 2)[:, None]
    rows = list(evaluate(routes))
    for ep in (8, 16):
        pooled = next(
            r for r in rows if r["ep"] == ep and r["width"] == 1 and r["start"] == 1 and r["stop_exclusive"] == 16382
        )
        expected = EXPERT_BYTES * (16 * 64 + 2 * (16381 - 64)) / 16381
        assert pooled["arms"]["same"]["distinct_bytes"] == expected
        assert pooled["arms"]["same"]["worst_rank_bytes"] == expected / 2
