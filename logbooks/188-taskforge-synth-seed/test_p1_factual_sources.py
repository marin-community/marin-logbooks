# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from p1_factual_sources import uniqueness_receipt, vetted_fact


@pytest.mark.parametrize("count", (0, 2, "1", True, None))
def test_factual_receipt_requires_one_same_label_candidate(count) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        uniqueness_receipt({"same_label_candidates": count, "relation_candidates": 1})


def test_factual_receipt_preserves_the_measured_candidate_counts() -> None:
    counts = {"same_label_candidates": 1, "relation_candidates": 1}
    assert uniqueness_receipt(counts) == counts


@pytest.mark.parametrize(
    ("prop", "title"),
    [("P195", "A filmmaker"), ("P576", "A recreated ministry"), ("P2044", "An escarpment")],
)
def test_one_kb_claim_does_not_admit_a_many_valued_fact(prop: str, title: str) -> None:
    assert (
        vetted_fact(
            {
                "subject": "Q12",
                "property": prop,
                "title": title,
                "same_label_candidates": 1,
                "relation_candidates": 1,
            },
            set(),
        )
        is None
    )


def test_rewording_does_not_restore_a_withdrawn_fact() -> None:
    seed = {
        "subject": "Q12",
        "property": "P61",
        "title": "2196 Cliff",
        "same_label_candidates": 1,
        "relation_candidates": 1,
    }
    assert vetted_fact(seed, set())["world_relation"] == "discoverer of a numbered minor planet"
    assert vetted_fact(seed, {("Q12", "P61")}) is None
