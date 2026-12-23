# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from .transfer import contrasts


def test_frozen_delta_beats_holding_even_when_the_gain_forecast_overshoots():
    # The level of the losses differs by draw. The gain change is the same.
    draws = np.array([[[10, 6], [9, 3]], [[8, 7], [9, 6]], [[9, 7], [6, 2]]])
    short, full, gain = contrasts(draws, (-1, -4))
    assert (gain.reference, gain.candidate, gain.forecast) == (4, 6, 3)
    assert gain.change.low == gain.change.high == 2
    assert gain.excess_absolute_error.low == gain.excess_absolute_error.high == -1
    assert full.excess_absolute_error.value == -2
    assert short.excess_absolute_error.high == pytest.approx(0.95)


def test_pure_short_loss_degradation_can_increase_gain():
    draws = np.array([[[7, 6], [9, 6]], [[8, 4], [10, 4]], [[9, 3], [11, 3]]])
    short, full, gain = contrasts(draws, None)
    assert gain.change.value == short.change.value == 2
    assert full.change.value == 0
    assert gain.excess_absolute_error is None
