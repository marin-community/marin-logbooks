# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import handoff


def test_frozen_artist_survives_room_change_and_minutes_use_the_new_rate():
    frozen, open_minutes = (handoff.example(31, 0, side) for side in (False, True))
    assert frozen.task.messages[1:] == open_minutes.task.messages[1:]
    assert "Use studio Tower and credit Ray" in frozen.task.messages[-1]["content"]
    assert (
        frozen.expected == '{"minutes":61,"artist":"Ivo","payment":793,"rate":13,"track":"saxophone","studio":"Tower"}'
    )
    assert (
        open_minutes.expected
        == '{"minutes":73,"artist":"Ivo","payment":949,"rate":13,"track":"saxophone","studio":"Tower"}'
    )


def test_retraction_recomputes_both_totals_and_preserves_the_protected_row():
    undo, keep = (handoff.example(31, 5, side) for side in (False, True))
    assert "lemon boxes to 59" in undo.task.messages[-1]["content"]
    assert "Retract the revision to olive boxes" in undo.task.messages[-1]["content"]
    assert undo.expected == (
        "fruit,boxes,kg\nquince,5,45\nolive,50,100\nlemon,56,560\napple,79,553\ncoconut,4,24\nTOTAL,194,1282"
    )
    assert keep.expected.endswith("olive,51,102\nlemon,56,560\napple,79,553\ncoconut,4,24\nTOTAL,195,1284")
