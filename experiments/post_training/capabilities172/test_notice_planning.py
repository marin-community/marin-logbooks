# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.capabilities172 import notice_length, notice_planning
from experiments.post_training.capabilities172.notice_planning import Cue


def test_fresh_topics_and_unambiguous_labels_across_the_six_forms():
    used = notice_length.events()
    topics = {x.topic for x in used}
    rooms = {x.room for x in used}
    for event in notice_planning.events():
        assert event.topic not in topics
        assert event.room != event.replaced
        assert not rooms & {event.room, event.replaced}
        assert event.replaced.casefold() not in event.topic.casefold()
        copies = [notice_planning.task(event, c).messages[0]["content"] for c in Cue]
        assert len(set(copies)) == len(Cue)
        assert all(text.startswith(copies[0]) for text in copies)
        assert all(text.count(event.replaced) == 1 for text in copies)


def test_suggested_target_does_not_change_minimum_and_omission_is_separate():
    rows = {}
    for e in notice_planning.events():
        for cue in Cue:
            value = f"{e.room} {e.day} {e.code}" + " word" * 297
            if cue == Cue.GENERIC:
                value += f" Moved from {e.replaced}."
            rows[notice_planning.task(e, cue).id] = {
                "answer": value,
                "usage": {"prompt_tokens": 120, "completion_tokens": 375},
                "finish_reason": "stop",
                "flags": {},
            }
    first = notice_planning.events()[0]
    rows[notice_planning.task(first, Cue.OMISSION).id]["finish_reason"] = "length"
    summary = notice_planning.summarize(rows)
    assert summary["checks"]["generic"]["size"]["correct"] == 48
    assert summary["checks"]["generic"]["both"]["distractor"] == 48
    assert summary["comparisons"]["generic_to_omission"]["wins"] == 47
    assert summary["comparisons"]["target_to_both"]["wins"] == 0
    assert summary["checks"]["target"]["both"]["correct"] == 48
