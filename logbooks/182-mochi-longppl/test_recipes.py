# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from .recipes import ARMS, compare, effects, winners


def test_recipe_transfer_uses_paired_effects_and_never_fits_recipient():
    data = np.array(
        [
            [8, 5, 9, 10, 8, 4, 3, 2, 5, 3, 30, 31, 32, 30, 30, 2, 5, 1, 1, 3],
            [7, 6, 5, 7, 7, 2, 4, 1, 2, 2, 12, 10, 9, 12, 12, 1, 0, 2, 3, 1],
            [11, 8, 11, 11, 11, 20, 17, 20, 20, 20, 2, 2, 2, 2, 2, 5, 6, 4, 3, 7],
        ],
        dtype=float,
    )
    blind, _ = effects(data[:, :16])
    assert "actual" not in blind
    verified, _ = effects(data)
    np.testing.assert_allclose(verified["prediction"], blind["prediction"])
    np.testing.assert_allclose(verified["prediction"][0], [0, -1, 1 / 3, 1, -1 / 3])
    decision = compare(verified["actual"], verified["prediction"])
    assert decision["choice"] == "odds8"
    assert decision["vs_ordinary"]["value"] == pytest.approx(3)
    assert decision["regret"]["value"] == pytest.approx(4)
    assert decision["shares"]["odds32"] == pytest.approx(0.5)


def test_empty_bootstrap_groups_never_credit_the_first_recipe():
    draws = np.zeros((4, len(ARMS)))
    draws[1] = np.nan
    draws[2:, -1] = -1
    result = winners(draws)
    assert result["choice"] == "ordinary"
    assert result["valid"] == 2
    assert result["shares"]["global20"] == 1
