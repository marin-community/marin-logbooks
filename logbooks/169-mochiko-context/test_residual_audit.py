# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import softmax

from .residual_audit import _reference_projection, check_residual
from .residual_report import GUARD
from .test_continuous_cache import TinyScorer

SHORT_GUARD = 3


class LeakedSuccessor(TinyScorer):
    """Contaminate only the last observed count. Its predictor and every earlier hidden state stay intact."""

    def __init__(self, source: str):
        super().__init__()
        self.source = source

    def _inputs(self, tokens, positions, targets):
        changed = tokens.copy()
        p = int(positions[0, 0])
        changed[:, p - SHORT_GUARD] = targets[:, 0] if self.source == "labels" else tokens[:, p + 1]
        return super()._inputs(changed, positions, targets)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("leak", [None, "suffix", "labels"])
def test_detects_counting_the_first_target_from_either_input(leak):
    scorer = TinyScorer() if leak is None else LeakedSuccessor(leak)
    tokens = np.array([3, 7, 7, 5, 3, 5, 7, 9, 5, 7, 5, 7, 5, 3, 0, 0], dtype=np.int32)
    positions = np.array([8, 9, 10, 11, 12, 13, 0, 0], dtype=np.int32)
    labels = np.array([7, 5, 7, 5, 3, 7, 0, 0], dtype=np.int32)
    result = check_residual(scorer, tokens, positions, labels, 6, guard=SHORT_GUARD)
    report = json.loads(json.dumps(result, allow_nan=False))
    suffix = [c for c in report["checks"] if c["kind"] == "suffix"]
    checks = {c["kind"]: c for c in report["checks"] if c["kind"] != "suffix"}
    assert [c["predictors"] for c in suffix] == [1, 2, 3, 5]
    if leak:
        assert not report["ok"] and not report["reference"]["ok"]
        assert suffix[0]["ok"] == (leak != "suffix")
        assert checks["labels"]["ok"] == (leak != "labels")
        return
    assert report["ok"]
    assert all(c["max_native_logp_diff"] == c["max_corrected_logp_diff"] == 0 for c in suffix)
    assert all(checks[k]["max_bias_shift"] == 0 for k in ("guard", "first_excluded", "labels"))
    assert checks["last_included"]["max_bias_shift"] > 0.1
    assert checks["last_included"]["max_bias_error"] < 1e-6


def test_reference_projection_truncates_an_incomplete_tile_at_the_guard():
    width = GUARD + 512
    states = np.zeros((1, width, 2), dtype=np.float32)
    states[0, :257, 0] = 1
    states[0, 257:, 1] = 1
    head = np.array([[2, 0, -3], [-1, 0, 9]], dtype=np.float32)
    indices = np.array([GUARD + 257, GUARD + 258], dtype=np.int32)
    expected, selected = _reference_projection(
        jnp.asarray(states, dtype=jnp.bfloat16), jnp.asarray(head, dtype=jnp.bfloat16), indices, int(indices[0]) - GUARD
    )
    np.testing.assert_allclose(expected, 257 * softmax(head[0].astype(np.float64)), rtol=1e-6)
    np.testing.assert_array_equal(selected, head[[1, 1]])
