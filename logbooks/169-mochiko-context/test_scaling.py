# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .forecast import ACTIVE
from .scaling import SMALL, UPDATES, fit_curve, predict


def test_recovery_extrapolates_known_size_dependence_with_shared_document_variation():
    sizes = np.array([ACTIVE[s] for s in SMALL])
    tau = 8.0 * np.sqrt(sizes / ACTIVE["d1024"])
    parent = np.array([[0.015, 0.002, -0.001], [0.016, 0.013, -0.018]])
    limit = np.array([[0.024, 0.026], [0.030, 0.032]])
    progress = 1 - (1 + np.array(UPDATES)[None, :] / tau[:, None]) ** -0.5
    grid = parent[:, :, None, None] + (limit[:, None, :, None] - parent[:, :, None, None]) * progress[None, :, None, :]
    curve = fit_curve(SMALL, parent, grid)
    held_parent = np.array([[-0.020], [-0.040]])
    held_tau = 8.0 * np.sqrt(ACTIVE["d2048"] / ACTIVE["d1024"])
    fraction = (1 + np.array(UPDATES) / held_tau) ** -0.5
    expected = limit[:, :, None] + (held_parent - limit)[:, :, None] * fraction
    np.testing.assert_allclose(predict(curve, "d2048", held_parent), expected, rtol=1e-10, atol=1e-12)
    from_pilot = predict(curve, "d2048", expected[:, :, 1], start=32)
    np.testing.assert_allclose(from_pilot[:, :, 2:], expected[:, :, 2:], rtol=1e-10, atol=1e-12)
