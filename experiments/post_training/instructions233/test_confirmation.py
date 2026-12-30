# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.instructions233 import confirmation as panel
from experiments.post_training.instructions233.screen import Prompt, Skill


def row(text: str) -> dict:
    return {
        "flags": {"unclosed_think": False},
        "finish_reason": "stop",
        "answer": text,
        "usage": {"completion_tokens": 25},
    }


@pytest.mark.parametrize(
    "domain,original,updated",
    [
        (panel.Domain.CLOCK, "09:45|08:00|Budget", "10:45|08:00|Budget"),
        (panel.Domain.CATALOG, "old-west-river.jpg|web|TX/37", "OLD_WEST_RIVER.jpg|web|TX/37"),
        (panel.Domain.ROUTE, "N|F-B-J-M-G-P|F", "N|F-P-G-M-J-B|F"),
        (panel.Domain.SHORTLIST, "Kite|Gull|742", "Loon|Gull|742"),
    ],
)
def test_scoped_retraction(domain: panel.Domain, original: str, updated: str):
    undo = panel.case_for("checker", domain, Skill.REVISION, 1, False, Prompt.NATIVE)
    keep = panel.case_for("checker", domain, Skill.REVISION, 1, True, Prompt.NATIVE)
    assert panel.score(undo, row(original)).solved and panel.score(keep, row(updated)).solved
    stale = panel.score(undo, row(updated))
    assert not stale.solved and not stale.decision and stale.retained
    assert not panel.score(keep, row(updated + "|extra")).solved


def test_ambiguous_answer_cannot_win_by_supplying_two_decisions():
    case = panel.case_for("checker", panel.Domain.CLOCK, Skill.AUTHORITY, 0, True, Prompt.NATIVE)
    text = '{"result":"00:00",' + json.dumps(case.target)[1:]
    assert not panel.score(case, row(text)).solved
