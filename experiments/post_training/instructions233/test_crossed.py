# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from experiments.post_training.instructions233 import clause_review, crossed


def accepted(index: int, locked: int, edited: int, second_allowed: bool) -> list[str]:
    _, question, answer = crossed.review(index, locked, edited, second_allowed)["messages"]
    lines = question["content"].split("Revision\n")[1].splitlines()
    parts = [json.loads(line.split(". ", 1)[1]) for line in lines]
    labels = clause_review.mask(len(parts), answer["content"])
    return clause_review.fragments(clause_review.accepted(" ".join(parts), labels))


def test_disallowed_conversion_keeps_the_new_value_and_an_unrelated_edit():
    expected = ["Keep the layout as before.", "Use 85 as the new value for corn.", "For oats, use 91."]
    assert accepted(1, 0, 0, False) == expected
    assert accepted(1, 0, 0, True) == [*expected[:2], "Use numeric storage for corn.", expected[2]]
    assert accepted(1, 1, 0, False) == [expected[0], "Set rice to 20.", *expected[1:]]


def test_withdrawal_and_protected_field_can_both_remove_an_edit():
    kept = ["Set drills to 66.", "Retract only the proposed change to brushes.", "Keep the layout as before."]
    assert accepted(0, 0, 0, False) == kept
    assert accepted(0, 1, 0, False) == ["For hammers, use 82.", *kept]
    assert accepted(0, 1, 1, False) == kept
    assert accepted(0, 1, 0, True)[:3] == ["For hammers, use 82.", "Set brushes to 25.", "Set drills to 66."]
