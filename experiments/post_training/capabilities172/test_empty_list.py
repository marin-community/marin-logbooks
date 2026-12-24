# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import empty_list, reference_count
from experiments.post_training.capabilities172.test_reference_count import answer, reply


def test_cues_preserve_the_confirmation_and_the_reference_choices():
    tasks = empty_list.cases("dev")
    for case in tasks:
        original, user = case.trial.task.messages
        system, question = case.task.messages
        assert question == user
        assert all(code in system["content"] for code in case.trial.codes)
        if case.cue in (empty_list.Cue.VALUE, empty_list.Cue.ALLOWED):
            assert system["content"].replace(f" ({case.cue.upper()}) as ", " as ") == original["content"]
        else:
            assert system["content"].startswith(original["content"])
    assert {t.trial.codes[0] for t in tasks}.isdisjoint(t.trial.codes[0] for t in empty_list.cases("reserved"))


def test_omitting_the_second_allowed_code_invalidates_only_its_paired_set():
    tests = empty_list.cases("reserved")
    rows = {c.task.id: reply(answer(c.trial)) for c in tests}
    case = next(
        c for c in tests if c.cue == empty_list.Cue.EMPTY and c.trial.permission == reference_count.Permission.SECOND
    )
    rows[case.task.id] = reply(answer(case.trial).replace(case.trial.codes[1], ""))
    result = empty_list.summarize("reserved", rows)
    assert result["sets"]["empty/neither"]["correct"] == 36
    assert result["sets"]["empty/second"]["correct"] == 35
    assert result["paired"]["both_cases/check_to_empty"]["losses"] == 1
    assert result["replies"]["empty/second"]["missing"] == 1
    rows.pop(case.task.id)
    with pytest.raises(ValueError, match="assigned replies"):
        empty_list.summarize("reserved", rows)
