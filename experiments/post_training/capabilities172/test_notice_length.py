# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import notice_length as nl
from experiments.post_training.capabilities172.notice_length import Request

EVENT = nl.Event("key", "a show", "Aster", "Tower", "Friday", "K12")


def _row(answer: str, finish: str = "stop") -> dict:
    return {
        "answer": answer,
        "finish_reason": finish,
        "usage": {"prompt_tokens": 100, "completion_tokens": 445},
        "flags": {},
    }


@pytest.mark.parametrize(
    "length,brief,long", [(119, True, False), (120, False, False), (299, False, False), (300, False, True)]
)
def test_explicit_whitespace_length(length: int, brief: bool, long: bool):
    row = _row("Friday, Aster\nK12.\t" + "read-aloud " * (length - 3))
    assert nl.grade(EVENT, Request.BRIEF, row)["both"].correct is brief
    for request in (Request.LONG, Request.PLAN):
        assert nl.grade(EVENT, request, row)["both"].correct is long


def test_label_checks_reject_old_room_or_partial_codes_even_in_short_reply():
    for answer in ("Friday Aster K12 (formerly tower).", "Friday Aster K123", "Friday AsterX K12", "friday Aster K12"):
        marks = nl.grade(EVENT, Request.BRIEF, _row(answer))
        assert marks["size"].correct and not marks["labels"].correct
    assert not nl.grade(EVENT, Request.BRIEF, _row("Friday Aster K12", "length"))["both"].correct


def test_short_and_long_must_pass_on_same_notice():
    rows = {}
    for e in nl.events():
        for request in Request:
            answer = f"{e.room} {e.code} {e.day}"
            if request in (Request.PLAN, Request.LONG):
                answer += " enjoy" * 300
            rows[e.task(request).id] = _row(answer)
    first, second, *_ = nl.events()
    rows[first.task(Request.BRIEF).id] = _row("Wrong venue")
    rows[second.task(Request.LONG).id] = _row("Too short")
    groups = nl.summary(rows)["outcomes"]
    assert groups["brief_and_long"]["correct"] == 46
    assert groups["brief_and_plan"]["correct"] == 47
    assert groups["long_both"]["correct"] == 47
    assert groups["free_both"]["correct"] == 48
