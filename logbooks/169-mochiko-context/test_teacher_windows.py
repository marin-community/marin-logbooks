# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from functools import partial

import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.model import _BATCH_AXES

from .teacher_windows import WindowPlan, matches, teacher_windows

SMALL = WindowPlan(windows=4, block=16, bridge=12, labels=6, start=64, stride=24, distance=16)


def _grams(tokens):
    return {tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)}


def _reference(tokens, segments, position, plan):
    query = _grams(tokens[position - plan.bridge : position])
    scores = {}
    for start in range(0, position - plan.distance - plan.block + 1, plan.block):
        if segments[start] < 0 or np.any(segments[start : position + plan.labels] != segments[start]):
            continue
        scores[start] = len(query & _grams(tokens[start : start + plan.block]))
    if len(scores) < 2 or max(scores.values()) < plan.min_matches:
        return None
    winner = max(scores, key=lambda s: (scores[s], s))
    return winner, {s for s in scores if abs(s - winner) == plan.block}


def test_rank_matches_reference_for_packed_rows_ties_and_shifted_label_boundaries():
    rng = np.random.default_rng(169)
    tokens = rng.integers(0, 5, (32, 144), dtype=np.int32)
    ids = np.zeros_like(tokens)
    # A single repeated gram in passage 0 must lose to more distinct overlaps in passage 1.
    tokens[0, :16] = 3
    tokens[0, 16:32] = [3] * 4 + [4] * 12
    tokens[0, 32:48] = 0
    tokens[0, 52:64] = [3] * 8 + [4] * 4
    # Three equal scores prefer the most recent eligible block ending exactly at the guard.
    tokens[1:9] = 7
    ids[2, 21] = -1  # Only one whole block remains, even though the original ID recurs.
    ids[3, 60] = 2  # Bridge split.
    ids[4, 69] = -1  # Last required label.
    ids[5, 70:] = -1  # First token after the labels.
    ids[6] = -1
    ids[7, 47] = 1
    tokens[8, :48] = 6  # All matches are too recent.
    ids[9:16, 26:41] = 3
    ids[16:24, 90:] = -1

    selected = jax.jit(partial(teacher_windows, plan=SMALL))(tokens, ids)
    assert selected.retrieved[0, 0] == 16
    assert selected.retrieved[1, 0] == 32
    assert selected.positions[5, 0] == 64
    for row in range(len(tokens)):
        for slot in range(SMALL.windows):
            pos = SMALL.start + slot * SMALL.stride
            expected = _reference(tokens[row], ids[row], pos, SMALL)
            actual = tuple(int(x[row, slot]) for x in selected)
            if expected is None:
                assert actual == (0, 0, 0, 0)
            else:
                winner, adjacent = expected
                assert actual[0] == pos and actual[1] == winner and actual[2] in adjacent and abs(actual[3]) == 1
    # Repeating the same matching word many times never meets a two-distinct-word threshold.
    strict = replace(SMALL, min_matches=2)
    assert teacher_windows(tokens[1:2], ids[1:2], strict).signs[0, 0] == 0


@pytest.mark.timeout(120)
def test_default_geometry_future_queries_and_passages_cannot_change_earlier_selection():
    plan = WindowPlan()
    positions = plan.start + np.arange(plan.windows) * plan.stride
    rng = np.random.default_rng(170)
    row = rng.integers(0, 128_256, 262_144, dtype=np.int32)
    for i, p in enumerate(positions):
        begin = i * plan.block
        row[p - plan.bridge : p] = row[begin : begin + plan.bridge]
    tokens = np.repeat(row[None, :], 1 + plan.windows, axis=0)
    for i, p in enumerate(positions):
        # Fill the suffix with the earlier query, including later query slots and candidate blocks.
        tokens[i + 1, p:] = np.resize(row[p - plan.bridge : p], len(row) - p)
    selected = jax.jit(teacher_windows)(tokens, np.zeros_like(tokens))
    np.testing.assert_array_equal(selected.positions[0], positions)
    for i, p in enumerate(positions):
        for x in selected:
            np.testing.assert_array_equal(x[0, : i + 1], x[i + 1, : i + 1])
        assert max(selected.retrieved[0, i], selected.control[0, i]) + plan.block <= p - plan.distance


def test_control_and_orientation_vary_independently_and_use_only_bridge_tokens():
    plan = replace(SMALL, windows=1)
    rng = np.random.default_rng(171)
    rows = rng.integers(0, 128_256, (1024, 72), dtype=np.int32)
    rows[:, 16:28] = rows[:, 52:64]
    run = jax.jit(partial(teacher_windows, plan=plan))
    selection = run(rows, np.zeros_like(rows))
    np.testing.assert_array_equal(selection.retrieved, 16)
    # Both choices must be represented at each sign on this fixed panel of independent bridges.
    for sign in (-1, 1):
        for side in (0, 32):
            count = np.count_nonzero((selection.signs == sign) & (selection.control == side))
            assert 180 < count < 330
    changed = rows[::-1].copy()
    changed[:, :16] = 999
    changed[:, 28:52] = 123
    changed[:, 64:] = 4500
    repeat = run(changed, np.zeros_like(changed))
    for original, rerun in zip(selection, repeat, strict=True):
        np.testing.assert_array_equal(original, rerun[::-1])


@pytest.mark.multidevice
@pytest.mark.timeout(120)
def test_complete_row_sharding_reproduces_choices_and_exact_noncopy_mask_on_cp8():
    rng = np.random.default_rng(172)
    tokens = rng.integers(0, 128_256, (8, 144), dtype=np.int32)
    tokens[:, 52:64] = tokens[:, 16:28]
    queries = rng.integers(0, 8, (8, 4, 9), dtype=np.int32)
    retrieved, control = rng.integers(0, 8, (2, 8, 4, 16), dtype=np.int32)
    queries[:, 0] = [1, 2, 3, 4, 1, 2, 3, 4, 5]
    retrieved[:, 0] = [9] * 12 + [1, 2, 3, 4]
    control[:, 0] = [1, 2, 3, 4, 5] + [10] * 11
    # Repeated hits count at both labels. A cross-passage 3,4,1,2 is never a valid hit.
    expected = np.empty((8, 4, 6), dtype=bool)
    for i, j in np.ndindex(8, 4):
        words = _grams(retrieved[i, j]) | _grams(control[i, j])
        expected[i, j] = [tuple(queries[i, j, k : k + 4]) in words for k in range(6)]
    np.testing.assert_array_equal(expected[0, 0], [True, False, False, False, True, True])

    results = []
    with use_cpu_devices(8):
        for cp in (1, 8):
            with jax.set_mesh(mesh := compact_grug_mesh(context_axis_size=cp)):
                spec = P(_BATCH_AXES)
                layout = NamedSharding(mesh, spec)

                def run(fn, *arrays, mesh=mesh, spec=spec, layout=layout):
                    local = jax.shard_map(fn, mesh=mesh, in_specs=spec, out_specs=spec)
                    return jax.jit(local)(*(jax.device_put(x, layout) for x in arrays))

                selected = run(partial(teacher_windows, plan=SMALL), tokens, np.zeros_like(tokens))
                results.append(tuple(np.asarray(x) for x in selected))
                np.testing.assert_array_equal(run(matches, queries, retrieved, control), expected)
    for left, right in zip(*results, strict=True):
        np.testing.assert_array_equal(left, right)
