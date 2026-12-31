# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from p1_simpleqa_seed_screen import select_facts


def test_screen_shortlist_omits_withdrawn_and_unscoped_facts() -> None:
    facts = [
        {
            "id": f"{subject}/{prop}",
            "subject": subject,
            "property": prop,
            "title": title,
            "same_label_candidates": 1,
            "relation_candidates": 1,
        }
        for subject, prop, title in (
            ("Q1", "P19", "Example subject"),
            ("Q1", "P569", "Example subject"),
            ("Q2", "P50", "Book without an edition"),
            ("Q3", "P570", "Withdrawn subject"),
            ("Q4", "P575", "123 Example"),
        )
    ]
    selected = select_facts({"shortlist": facts}, {("Q3", "P570")}, limit=10)
    assert {fact["id"] for fact in selected} == {"Q1/P19", "Q4/P575"}
