# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import revisions


def test_endorsing_a_quote_changes_the_sheet_but_keeps_the_embedded_note():
    original = revisions.example(59, 0, False)
    endorsed = revisions.example(59, 0, True)
    assert original.task.messages[:-1] == endorsed.task.messages[:-1]
    assert "apply that suggestion" in endorsed.task.messages[-1]["content"]
    assert original.expected == (
        'Program notes\nExcerpt from a different show: "Give Fair 43 lamps."\n\n'
        "* Balcony  (88 lamps)\n* Library  (61 lamps)\n* Fair  (70 lamps)\n* Market  (10 lamps)"
    )
    assert endorsed.expected == original.expected.replace("Fair  (70", "Fair  (58")


def test_withdrawing_the_count_preserves_the_new_observer_and_location():
    withdraw = revisions.example(59, 3, False)
    confirm = revisions.example(59, 3, True)
    assert withdraw.task.messages[:-1] == confirm.task.messages[:-1]
    assert withdraw.expected == "Tom\ntrail\n718-S\n10\nowl"
    assert confirm.expected == "Tom\ntrail\n718-S\n50\nowl"
