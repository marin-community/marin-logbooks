# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check sparse cue sampling against a chronological, exact CPU reference."""

from collections import defaultdict
from functools import partial

import jax
import numpy as np

from .cue_targets import sample_cues


def _reference(tokens, weights, segments, guard, negatives):
    """Enumerate all legal predictors and key slots without sorting or hashing token IDs."""
    found = {}
    previous = defaultdict(list)
    start = 0
    for i in range(len(tokens) - 1):
        if i == 0 or segments[i] != segments[i - 1]:
            previous.clear()
            start = i
        if segments[i] < 0 or i < start + 3:
            continue
        cue = tuple(tokens[i - 3 : i + 1])
        matches = previous[cue]
        matches.append(i)
        if len(matches) != 2 or weights[i] <= 0 or segments[i + 1] != segments[i]:
            continue
        j = matches[0]
        if j + 2 > i - guard:
            continue
        left = max(start, min(j + 1 - 8192, i - guard - 16_384))
        stop = min(left + 16_384, i - guard)
        slots = [k for k in range(left, stop) if k + 1 < j - 3 - 8 or k > j + 2 + 8]
        if len(slots) >= negatives:
            found[i] = j + 1, slots
    return found


def _bounds(segments):
    indices = np.arange(segments.shape[1], dtype=np.int32)
    change = np.pad(np.diff(segments, axis=1) != 0, ((0, 0), (1, 0)))
    lower = np.maximum.accumulate(np.where(change, indices, 0), axis=1)
    return lower, segments >= 0


def _check(sample, tokens, weights, segments, guard, negatives):
    rows, count = sample.positions.shape
    assert sample.keys.shape == (rows, count, negatives + 1)
    for b in range(rows):
        expected = _reference(tokens[b], weights[b], segments[b], guard, negatives)
        assert sample.eligible[b] == len(expected)
        keep = sample.weights[b] > 0
        positions = sample.positions[b, keep]
        assert len(set(positions)) == len(positions) == min(len(expected), count)
        assert not sample.positions[b, ~keep].any()
        assert not sample.keys[b, ~keep].any()
        np.testing.assert_array_equal(sample.weights[b, keep], weights[b, positions])
        for i, keys in zip(positions, sample.keys[b, keep], strict=True):
            continuation, slots = expected[i]
            assert keys[0] == continuation
            assert len(set(keys)) == len(keys)
            for shift in (0, 1):
                assert np.all(keys + shift <= i - guard)
                assert np.all(segments[b, keys + shift] == segments[b, i])
            for n, k in enumerate(keys[1:]):
                assert k in slots[n * len(slots) // negatives : (n + 1) * len(slots) // negatives]


def test_exact_occurrence_count_and_shift_guard_in_packed_documents():
    # j=60, i=126. The shifted key sits exactly at the distance guard.
    x = np.tile(np.arange(224, dtype=np.int32), (12, 1))
    x[:, 123:127] = x[:, 57:61]
    weights = np.ones_like(x, dtype=np.float32)
    weights[:, 126] = 0.125
    weights[:, 60] = 0  # Earlier evidence remains visible even with no supervision there.
    segments = np.zeros_like(x)
    x[1, 57:61] += 1000
    x[1, 58:62] = x[1, 123:127]  # Shift would violate the guard by one.
    segments[2, 127:] = 1
    segments[3, 58:] = 1  # Straddle the old cue.
    segments[4, 85] = -1  # Original ID recurs after padding.
    x[5, 28:32] = x[5, 57:61]  # Second prior, still in this document.
    x[6, 6:10] = x[6, 57:61]
    segments[6, :20] = 1  # Duplicate before the new document starts.
    weights[7, 126] = 0
    segments[8, :] = -1
    segments[9, 127] = -1
    x[10, 123] += 65_536  # Distinct token IDs sharing the same low 16 bits.
    x[11, 189:193] = x[11, 57:61]  # A later match cannot affect this one.
    sample = jax.device_get(
        jax.jit(partial(sample_cues, guard=64, negatives=5, count=16))(x, weights, *_bounds(segments))
    )
    _check(sample, x, weights, segments, 64, 5)
    np.testing.assert_array_equal(sample.eligible, [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])


def test_only_complete_negative_strata_qualify_and_padding_is_safe():
    # With j=17 and i=35 only keys 0..4 survive the margin. There are
    # exactly enough in the first row and one too few in the second.
    x = np.tile(np.arange(48, dtype=np.int32), (2, 1))
    x[:, 32:36] = x[:, 14:18]
    weights = np.ones_like(x, dtype=np.float32)
    segments = np.zeros_like(x)
    segments[1, 0] = -1
    sample = jax.device_get(jax.jit(partial(sample_cues, guard=16, negatives=5))(x, weights, *_bounds(segments)))
    _check(sample, x, weights, segments, 16, 5)
    np.testing.assert_array_equal(sample.eligible, [1, 0])
    np.testing.assert_array_equal(sample.keys[0, 0], [18, 0, 1, 2, 3, 4])


def test_label_and_suffix_perturbation_preserve_an_individual_predictors_keys():
    x = np.tile(np.arange(512, dtype=np.int32), (2, 1))
    x[:, 308:312] = x[:, 80:84]
    x[1, 312:] = x[1, 84:284]  # Turn a mismatching label into a long exact copy.
    weights = np.ones_like(x, dtype=np.float32)
    segments = np.zeros_like(x)
    sample = jax.device_get(jax.jit(partial(sample_cues, guard=64, count=256))(x, weights, *_bounds(segments)))
    _check(sample, x, weights, segments, 64, 31)
    # The row's final token has no supervised successor.
    np.testing.assert_array_equal(sample.eligible, [1, 200])
    keys = [sample.keys[b, sample.positions[b] == 311] for b in (0, 1)]
    np.testing.assert_array_equal(keys[0], keys[1])


def test_seeded_subsampling_against_oracle_with_repeated_and_overlapping_cues():
    rng = np.random.default_rng(83)
    x = rng.integers(0, 5, (8, 512), dtype=np.int32)
    x[0, 320:400] = x[0, :80]
    x[1, 60:160] = 1
    segments = np.zeros_like(x)
    segments[2, 189:231] = -1
    segments[3, :228] = 1
    segments[4, 200:400] = 2
    weights = rng.choice(np.array([0, 0.25, 0.5, 1], dtype=np.float32), x.shape)
    args = x, weights, *_bounds(segments)
    sample = jax.jit(partial(sample_cues, guard=32, count=8, negatives=7), static_argnames=("seed",))
    result = jax.device_get(sample(*args, seed=169))
    _check(result, x, weights, segments, 32, 7)
    assert np.max(result.eligible) > 8
    assert not np.array_equal(result.positions, sample(*args, seed=170).positions)
    reversed_rows = jax.device_get(sample(*(v[::-1] for v in args), seed=169))
    for original, reverse in zip(result, reversed_rows, strict=True):
        np.testing.assert_array_equal(original, reverse[::-1])


def test_full_262k_row_uses_local_band_for_both_shifted_and_unshifted_keys():
    x = np.arange(262_144, dtype=np.int32)[None]
    x[:, 199_997:200_001] = x[:, 89_997:90_001]
    weights = np.ones_like(x, dtype=np.float32)
    segments = np.zeros_like(x)
    sample = jax.device_get(jax.jit(sample_cues)(x, weights, *_bounds(segments)))
    assert sample.eligible[0] == 1
    assert sample.positions[0, 0] == 200_000
    keys = sample.keys[0, 0]
    assert keys[0] == 90_001
    assert len(set(keys)) == 32
    assert np.all((keys >= 90_001 - 8192) & (keys < 90_001 + 8192))
    assert np.all(keys + 1 <= 200_000 - 65_536)
