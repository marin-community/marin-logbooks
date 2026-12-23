# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from .agent_report import Calls, paired_repositories


def test_pool_bytes_after_resampling_whole_repositories():
    # The first repo owns two sessions. Its early call is excluded by start.
    base = {
        "a": Calls(0, (10, 100), (6, 2), np.array([[100.0, 1.0], [4.0, 2.0]])),
        "b": Calls(0, (105,), (8,), np.array([[6.0, 4.0]])),
        "c": Calls(1, (110,), (10,), np.array([[30.0, 20.0]])),
    }
    other = {uid: Calls(x.repo, x.history, x.sizes, x.bits / 2) for uid, x in base.items()}
    totals, draws = paired_repositories([base, other], 100, 200)
    assert totals == dict(start=100, bytes=20, calls=3, repos=2)
    np.testing.assert_allclose(draws[0, 0], [2.0, 1.3])
    np.testing.assert_allclose(draws[:, 1], draws[:, 0] / 2)
    np.testing.assert_allclose(np.unique(draws[:, 0], axis=0), [[1.0, 0.6], [2.0, 1.3], [3.0, 2.0]])


def test_reject_shifted_argument_boundaries_despite_equal_total_bytes():
    bits = np.ones((2, 2))
    a = Calls(1, (2, 6), (3, 2), bits)
    b = Calls(1, (2, 6), (2, 3), bits)
    with pytest.raises(ValueError, match="Mismatched calls"):
        paired_repositories([{"x": a}, {"x": b}], 0)
