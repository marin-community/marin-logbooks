# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Selection checks for the matched Snowball preference trial."""

import pytest

from .preference_pairs import Kind, Pair, select


def test_selection_reserves_scarce_direct_faults_and_matches_lengths():
    pool = {
        Kind.GSM: {
            "shared": Pair({"id": "shared-accuracy"}, 100, 100),
            "near": Pair({"id": "near"}, 100, 105),
            "far": Pair({"id": "far"}, 100, 119),
        },
        Kind.BOUNDARY: {"shared": Pair({"id": "shared-boundary"}, 100, 101)},
        Kind.ALGEBRA: {"math": Pair({"id": "math"}, 110, 109)},
        Kind.SHORTER: {"length": Pair({"id": "length"}, 100, 180)},
    }
    assert {row["id"] for row in select(pool, 1)} == {"near", "shared-boundary", "math", "length"}


def test_selection_never_recycles_a_question_to_fill_a_group():
    candidate = Pair({"id": "repeat"}, 10, 11)
    with pytest.raises(ValueError, match="boundary"):
        select({kind: {"one": candidate} for kind in Kind}, 1)
