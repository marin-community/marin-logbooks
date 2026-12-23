# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .cache_grid import GUARDS, TEMPERATURES, WEIGHTS, cache_record


def test_cache_mixture_preserves_unavailable_rows_and_penalizes_misses():
    logps = np.log([0.25, 0.5, 0.125])
    masses = np.full((3, len(GUARDS), len(TEMPERATURES)), np.nan)
    masses[1:, 0, :] = [[0.75], [0]]
    masses[2, 1, -1] = 1
    masses[2, 1, :-1] = 0
    totals = np.asarray(cache_record(logps, masses, np.array([0, 16384, 16385]))["bits"])
    w = np.asarray(WEIGHTS)
    np.testing.assert_allclose(totals[0, 2], -np.log2(0.25 * (0.5 + w * 0.25) * 0.125 * (1 - w)))
    np.testing.assert_allclose(totals[1, 0], 6 - np.log2(1 - w))
    np.testing.assert_allclose(totals[1, -1], -np.log2(0.25 * 0.5 * (0.125 + w * 0.875)))
