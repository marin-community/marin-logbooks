# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import jax.numpy as jnp
import numpy as np
import pytest
from levanter.data.text.examples import GrugLmExample

from .pool_audit import Anchors, compare


def test_prefilter_requires_a_full_match_even_at_the_right_edge():
    index = Anchors()
    anchor = np.arange(64)
    index.add("code", "p", anchor)
    index.add("book", "b", anchor)
    almost = np.r_[anchor[:-1], 99]
    assert not index.matches(almost)
    assert index.matches(np.r_[almost, -1, anchor]) == {("book", "b"), ("code", "p")}


def test_actual_exposure_excludes_transitions_and_distinguishes_preexisting_overlap():
    anchors = Anchors()
    anchors.add("code", "old", np.arange(64))
    anchors.add("agent", "new", np.arange(65536 - 64, 65536))
    segments = jnp.arange(65536) // 32768
    packed = GrugLmExample.causal(jnp.arange(65536) % 32768, segment_ids=segments)
    whole = GrugLmExample.causal(jnp.arange(65536), segment_ids=jnp.zeros_like(segments))
    result = compare([packed, packed], [packed, whole], anchors)
    assert result["changed_rows"] == 1
    assert result["control"]["after_48k"] == 0
    assert result["control"]["repeated_rows"] == 1
    assert result["candidate"]["after_63k"] == pytest.approx((65535 - 64512) / (65535 + 2 * 32767))
    assert result["candidate"]["intact"] == result["candidate"]["reaches_63k"] == 1
    assert result["candidate"]["repeated_rows"] == 0
    assert result["candidate"]["overlap"] == {"code": 1, "agent": 1}
    assert result["added_overlap"] == {"agent": 1}
