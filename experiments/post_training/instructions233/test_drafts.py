# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import drafts


def test_undoing_a_count_keeps_the_move_and_recomputes_mass_at_the_corrected_weight():
    cancel, keep = (drafts.example(73, 4, side) for side in (False, True))
    assert cancel.task.messages[:-1] == keep.task.messages[:-1]
    assert cancel.task.messages[2]["content"] == "26,Kyoto,Accra,598,Jia"
    assert "Cancel my edit to the piece count" in cancel.task.messages[-1]["content"]
    assert cancel.expected == "26,Riga,Accra,364,Jia"
    assert keep.expected == "17,Riga,Accra,238,Jia"


def test_strict_threshold_only_restricts_the_score_under_review():
    equal, below = (drafts.example(73, 9, side) for side in (False, True))
    assert equal.task.messages[1:] == below.task.messages[1:]
    assert "strictly below 41" in equal.task.messages[0]["content"]
    assert "strictly below 42" in below.task.messages[0]["content"]
    assert equal.expected == "Club:Points\nBees:52\nWaves:50\nFoxes:8\nSuns:5"
    assert below.expected == "Club:Points\nBees:52\nWaves:41\nFoxes:8\nSuns:5"
