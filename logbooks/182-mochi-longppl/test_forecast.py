# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .forecast import TARGET, predictions


def test_forecast_aligns_unequal_training_budgets_and_preserves_paired_draws():
    offsets = np.array([[1.0, 3.0], [3.0, 4.0]])
    slopes = np.array([[0.5, -0.4], [0.2, 0.1]])
    pilot = {0: offsets, **{t: offsets + slopes * np.log2(t / 128) for t in [256, 512, 1024]}}
    donors = [
        {0: offsets + 40, **{t: offsets + 40 + scale * slopes * np.log2(t / end) for t in (16, 64, end)}}
        for end, scale in ((95, 1), (254, 3))
    ]
    results = predictions(donors, pilot)
    np.testing.assert_allclose(results["log_line"], offsets + slopes * np.log2(TARGET / 128))
    for start in (512, 1024):
        np.testing.assert_allclose(results[f"transfer_{start}"], pilot[start] + 2 * slopes * np.log2(TARGET / start))
    np.testing.assert_allclose(results["transfer_0"], offsets)
