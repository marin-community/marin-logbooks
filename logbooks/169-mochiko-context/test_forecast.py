# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from .forecast import ACTIVE, forecast


def test_forecast_excludes_holdout_and_preserves_paired_document_variation():
    rungs = ["d512", "d768", "d1024", "d1536"]
    sizes = np.array([ACTIVE[k] for k in rungs])
    # All draws share the same size slope, with an arbitrary composition effect per resample.
    values = 0.01 * np.log(sizes)[None, :] + np.array([0.0, -0.02, 0.01, 0.02])[:, None]
    predicted = forecast("book", "delta_gain", values[:, :3], rungs[:3], rungs[-1])
    np.testing.assert_allclose(predicted.forecast.value, values[0, -1], atol=1e-12)
    values[:, -1] += 0.03
    tested = forecast("book", "delta_gain", values, rungs[:3], rungs[-1])
    assert tested.forecast == predicted.forecast
    assert tested.error is not None
    np.testing.assert_allclose([tested.error.value, tested.error.low, tested.error.high], -0.03, atol=1e-12)
