# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import softmax

from .conditional_audit import _project, check_conditional
from .conditional_report import ARMS
from .test_continuous_cache import TinyScorer
from .test_residual_audit import SHORT_GUARD, LeakedSuccessor


def _audit(scorer, guard, temperature):
    # For SHORT_GUARD the final bank token and the first label coincide. Both planted leaks
    # reproduce the entire baseline, including its numerical reference, until the first target changes.
    tokens = np.array([3, 7, 7, 5, 3, 7, 7, 9, 5, 7, 5, 7, 5, 3, 0, 0], dtype=np.int32)
    positions = np.array([8, 9, 10, 11, 12, 13, 0, 0], dtype=np.int32)
    targets = np.array([7, 5, 7, 5, 3, 7, 0, 0], dtype=np.int32)
    report = check_conditional(scorer, tokens, positions, targets, 6, guard=guard, temperature=temperature)
    return json.loads(json.dumps(report, allow_nan=False))


@pytest.mark.timeout(180)
@pytest.mark.parametrize(("guard", "temperature"), [(0, 32.0), (SHORT_GUARD, 16.0)])
def test_all_arms_are_causal_through_a_padded_continuation(guard, temperature):
    report = _audit(TinyScorer(), guard, temperature)
    assert report["ok"]
    assert report["max_native_logp_diff"] == 0
    assert report["baseline"]["max_delta_error_bits"].keys() == ARMS.keys()
    assert max(report["baseline"]["max_delta_error_bits"].values()) < 5e-6
    boundary = report["numerical"]["boundary"]
    assert boundary["max_excluded_shift_bits"] == 0
    assert boundary["conditional_shift_bits"] > 0.1
    cuts = [row for row in report["checks"] if row["kind"] == "suffix"]
    assert [row["predictors"] for row in cuts] == [1, 2, 3, 5]
    assert all(row["max_native_logp_diff"] == row["max_corrected_logp_diff"] == 0 for row in cuts)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("leak", ["suffix", "labels"])
def test_detects_target_leakage_that_passes_the_baseline_numerical_check(leak):
    report = _audit(LeakedSuccessor(leak), SHORT_GUARD, 8.0)
    assert report["baseline"]["ok"] and report["numerical"]["ok"]
    assert not report["ok"]
    failures = [row["kind"] for row in report["checks"] if not row["ok"]]
    assert failures == [leak]


def test_reference_respects_nonuniform_weights_and_partial_final_tile():
    width = 65_536
    count = 64_511 - 16_384
    states = np.zeros((1, width, 2), np.float32)
    states[0, : count - 1, 0] = 1
    states[0, count - 1 :, 1] = 1
    head = np.array([[0, 2, 1], [4, -1, 3]], dtype=np.float32)
    weights = np.ones((2, count), np.float32)
    weights[1, :-1] = 0
    weights[1, -1] = 2
    indices = np.array([count - 2, count - 1], dtype=np.int32)
    projected, logits = _project(
        jnp.asarray(states, dtype=jnp.bfloat16), jnp.asarray(head, dtype=jnp.bfloat16), indices, weights, count
    )
    first, last = softmax(head.astype(np.float64), axis=1)
    np.testing.assert_allclose(projected[0], (count - 1) * first + last, rtol=1e-5)
    np.testing.assert_allclose(projected[1], 2 * last, rtol=1e-6)
    np.testing.assert_array_equal(logits, head)
