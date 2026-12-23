# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from .suffix_cache import follower_likelihoods, interpolate


def test_only_completed_distant_followers_and_no_lookahead():
    # Two old 1->2 transitions, one 1->3, one recent 1->4.
    prompt = [1, 2, 1, 2, 1, 3, 1, 4, 1]
    p = follower_likelihoods(prompt, [2, 1, 3, 2], 1, 2)
    assert p[0] == pytest.approx(2 / 3)
    assert p[2] == pytest.approx(1 / 4)
    np.testing.assert_equal(p[:2], follower_likelihoods(prompt, [2, 1, 1], 1, 2)[:2])


@pytest.mark.parametrize("order", [0, 1, 2, 3, 8])
def test_interpolation_normalized_for_all_possible_labels(order):
    history = [0, 1, 2, 0, 1, 0, 1, 2, 0, 1]
    model = np.array([0.05, 0.25, 0.70])
    followers = np.array([follower_likelihoods(history, [i], order, 2)[0] for i in range(3)])
    bits = interpolate(-np.log2(model), followers, np.array([0.0, 0.5, 0.99]))
    probs = np.exp2(-bits)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    np.testing.assert_allclose(probs[0], model)
    if order == 2:
        np.testing.assert_allclose(probs[1], 0.5 * model + [1 / 6, 0, 1 / 3])
    if order == 8:
        np.testing.assert_allclose(probs[-1], model)


def test_rare_misses_and_first_eligible_follower():
    p = follower_likelihoods([1, 3, 1], [2, 1, 3], order=1, guard=2)
    assert np.isnan(p[0]) and np.isnan(p[1]) and p[2] == 1.0
    mixed = interpolate(np.array([2000.0, 2000.0, 2000.0]), np.array([np.nan, 0.0, 1.0]), np.array([0.5]))
    np.testing.assert_allclose(mixed[0], [2000.0, 2001.0, 1.0])
