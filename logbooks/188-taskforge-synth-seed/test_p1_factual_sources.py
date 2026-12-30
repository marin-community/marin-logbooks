# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from p1_factual_sources import uniqueness_receipt


@pytest.mark.parametrize("count", (0, 2, "1", True, None))
def test_factual_receipt_requires_one_same_label_candidate(count) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        uniqueness_receipt({"same_label_candidates": count, "relation_candidates": 1})


def test_factual_receipt_preserves_the_measured_candidate_counts() -> None:
    counts = {"same_label_candidates": 1, "relation_candidates": 1}
    assert uniqueness_receipt(counts) == counts
