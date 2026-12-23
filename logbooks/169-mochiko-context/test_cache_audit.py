# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from .cache_audit import check_cache, reference_masses
from .test_continuous_cache import TinyScorer


def test_fp64_reference_normalizes_by_token_and_excludes_the_immediate_successor():
    # The last query has two parallel and two orthogonal keys with different vector lengths.
    # Its true next token appears only in the unseen suffix.
    hidden = np.array([[0, 3], [4, 0], [0, 2], [2, 0], [5, 0], [5, 0]], dtype=np.float32)
    tokens = np.array([3, 9, 4, 9, 4, 6])
    positions = np.array([1, 1, 4, 4, 4])
    labels = np.array([9, 4, 9, 4, 6])
    masses = reference_masses(hidden, tokens, positions, labels)
    low = 1 / (1 + np.exp(32.0))
    np.testing.assert_allclose(masses, [1, 0, low, 1 - low, 0], rtol=1e-13, atol=0)


class ShiftedScorer(TinyScorer):
    """Deliberately leak one future token at each predictor through a misaligned scoring input."""

    def _inputs(self, tokens, positions, targets):
        return super()._inputs(np.roll(tokens, -1, axis=1), positions, targets)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("scorer_class", [TinyScorer, ShiftedScorer])
def test_native_bf16_audit_distinguishes_one_token_lookahead(scorer_class):
    tokens = np.array([3, 7, 7, 5, 3, 5, 7, 9, 5, 7, 5, 7, 5, 3, 0, 0], dtype=np.int32)
    targets = np.array([5, 7, 5, 3, 7], dtype=np.int32)
    result = check_cache(scorer_class(), tokens, valid=14, targets=targets)
    report = json.loads(json.dumps(result, allow_nan=False))
    assert report["continuation_predictors"] == report["continuation_hits"] == 5
    assert [cut["keys"] for cut in report["cuts"]] == [2, 4, 8, 12]
    if scorer_class is ShiftedScorer:
        assert not report["ok"]
        assert all(not cut["ok"] for cut in report["cuts"])
        assert report["reference_mass"]["support_mismatches"] > 0
    else:
        assert report["ok"]
        assert report["max_native_logp_diff"] == 0
        assert all(cut["max_logp_diff"] == cut["mass"]["max_abs"] == 0 for cut in report["cuts"])
