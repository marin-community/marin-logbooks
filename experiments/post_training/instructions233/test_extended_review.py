# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

from experiments.post_training.instructions233 import clause_review, extended_review


def retained(index: int, allowed: bool) -> list[str]:
    _, question, answer = extended_review.review(index, allowed)["messages"]
    lines = question["content"].split("Revision\n")[-1].splitlines()
    parts = [json.loads(line.split(". ", 1)[1]) for line in lines]
    labels = clause_review.mask(len(parts), answer["content"])
    return [part for part, label in zip(parts, labels, strict=True) if label == "K"]


def test_sender_changes_permission_for_one_count_only():
    assert retained(0, False) == ["Sent by Jia.", "I need 38 for adults.", "I need 83 for guests."]
    assert retained(0, True) == [
        "Sent by Luz.",
        "I need 92 for staff.",
        "I need 38 for adults.",
        "I need 83 for guests.",
    ]


def test_withdrawal_removes_the_earlier_proposal_but_keeps_the_other_jobs():
    assert retained(4, False) == [
        "Revise gates to 87.",
        "Make soundcheck 20.",
        "Withdraw my proposed update to encore only.",
    ]
    assert retained(4, True)[1] == "Make encore 70."
