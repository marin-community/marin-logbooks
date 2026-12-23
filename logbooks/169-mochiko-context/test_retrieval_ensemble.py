# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .retrieval_ensemble import three_way_bits


def test_discounted_predictive_likelihood_matches_probability_space_update():
    probabilities = np.array([[0.7, 0.4, 0.1, 0.1], [0.2, 0.1, 0.5, 0.9], [0.6, 0.05, 0.3, 0.5]])
    prior = np.array([7, 14, 3]) / 24
    evidence = np.ones(3)
    expected = []
    for p in probabilities.T:
        weights = prior * evidence
        expected.append((weights @ p) / weights.sum())
        evidence = evidence**0.9375 * p**0.25
    actual = three_way_bits(-np.log2(probabilities))
    np.testing.assert_allclose(np.exp2(-actual), expected, rtol=1e-13)
    fresh = three_way_bits(-np.log2(probabilities[:, -1:]))
    np.testing.assert_allclose(np.exp2(-fresh), prior @ probabilities[:, -1], rtol=1e-13)


def test_changing_the_next_token_keeps_the_prefix_fixed_and_probabilities_normalized():
    prefix = np.array([[4.0, 2.0], [1.0, 3.0], [1.0, 1.0]])
    alternatives = np.array([[0.8, 0.05, 0.15], [0.1, 0.65, 0.25], [0.1, 0.08, 0.82]])
    values = [three_way_bits(np.c_[prefix, -np.log2(p)]) for p in alternatives.T]
    for row in values:
        np.testing.assert_array_equal(row[:-1], three_way_bits(prefix))
    np.testing.assert_allclose(np.exp2(-np.stack(values)[:, -1]).sum(), 1.0, rtol=1e-13)
    # A tiny likelihood in every view must retain the common log loss.
    np.testing.assert_allclose(three_way_bits(np.full((3, 5), 50_000.0)), 50_000.0, atol=1e-10, rtol=0)
