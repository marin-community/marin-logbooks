# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import roles


def test_unauthorized_page_edit_does_not_block_new_packaging():
    # 4 packets, 6 copies each, 5 pages per copy, plus 9 sample sheets.
    fixed, rotating = (roles.example(23336, 4, False, focus) for focus in roles.Focus)
    assert fixed.task.messages[1:3] == rotating.task.messages[1:3]
    assert "Only Pat may change pages." in rotating.task.messages[0]["content"]
    assert "Forwarded request from Luz — Change pages to 18." in rotating.task.messages[-1]["content"]
    assert rotating.expected == "5 8 10 9 409"
    assert fixed.expected == "18 4 10 9 729"
    for focus in roles.Focus:
        assert roles.example(23336, 4, True, focus).expected == "18 8 10 9 1449"


def test_quoted_schedule_edit_is_ignored_while_a_direct_request_applies():
    blocked, applied = (roles.example(23336, 9, side, roles.Focus.ROTATING) for side in (False, True))
    assert blocked.task.messages[:-1] == applied.task.messages[:-1]
    assert blocked.expected == (
        "# Saturday\n\nsoundcheck  /  Studio  /  stage 5\nopening  /  Patio  /  stage 13\n"
        "gates  /  Balcony  /  stage 3\nencore  /  Loft  /  stage 11"
    )
    assert applied.expected == blocked.expected.replace("stage 5", "stage 8")


def test_partial_cancellation_updates_two_columns_from_original_pixels():
    cancelled, confirmed = (roles.example(23336, 8, side, roles.Focus.ROTATING) for side in (False, True))
    assert cancelled.task.messages[:-1] == confirmed.task.messages[:-1]
    assert "Cancel my edit to red alone" in cancelled.task.messages[-1]["content"]
    assert cancelled.expected == "alpha,blue,red,green\n40,70,67,78\n43,37,46,89\n82,29,78,95\n50,58,35,72"
    assert confirmed.expected == "alpha,blue,red,green\n40,70,70,78\n43,37,49,89\n82,29,81,95\n50,58,38,72"
