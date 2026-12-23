# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.capabilities172 import booking, booking_eval


def test_revision_diagnosis_separates_stale_totals_and_ignored_quotes_from_truncation():
    cases = booking.cases("dev")
    rows = {
        f"{case.identifier}/{name}": {
            "answer": json.dumps(target),
            "flags": {"unclosed_think": False},
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 12, "completion_tokens": 40},
        }
        for case in cases
        for name, target in case.expected.items()
    }
    first, second, third, fourth = cases[:4]
    stale = {**first.expected["feedback"], "total": first.expected["direct_original"]["total"]}
    rows[f"{first.identifier}/feedback"]["answer"] = json.dumps(stale)
    rows[f"{second.identifier}/quote"]["answer"] = json.dumps(second.expected["feedback"])
    rows[f"{third.identifier}/direct_original"]["finish_reason"] = "length"
    rows[f"{fourth.identifier}/indirect"]["flags"]["unclosed_think"] = True
    wrapped = rows[f"{fourth.identifier}/solution"]
    wrapped["answer"] = "```json\n" + wrapped["answer"] + "\n```"
    result = booking_eval.summarize("dev", rows)
    fields = result["fields"]["all"]
    assert fields["feedback"]["changed_choice_old_total"] == 1
    assert fields["solution"]["only_fences_wrong"] == 1
    assert fields["solution"]["correct"] == len(cases) - 1
    assert fields["feedback"]["choice"] == len(cases)
    assert fields["feedback"]["total"] == len(cases) - 1
    assert fields["indirect"]["eligible"] == len(cases) - 1
    assert result["scores"]["permission"]["correct"] == len(cases) - 2
    assert result["scores"]["revision"]["correct"] == len(cases) - 3
    assert result["scores"]["all"]["correct"] == len(cases) - 4
    restricted = result["when_direct_correct"]["revision"]
    assert (restricted["n"], restricted["correct"]) == (len(cases) - 1, len(cases) - 4)
    assert restricted["response_tokens"] == (len(cases) - 1) * 3 * 40
    rows.pop(f"{second.identifier}/solution")
    with pytest.raises(ValueError, match="Incomplete"):
        booking_eval.summarize("dev", rows)


def test_proposal_is_never_available_to_the_direct_original_or_revised_branch():
    tasks = {t.id: t for t in booking_eval.panel("dev").tasks}
    for case in booking.cases("dev"):
        for branch in booking_eval.DIRECT:
            messages = tasks[f"{case.identifier}/{branch}"].messages
            assert [m["role"] for m in messages] == ["user"]
            assert json.dumps(case.expected[branch]) not in messages[0]["content"]
        for branch in (*booking_eval.REVISION, "solution"):
            messages = tasks[f"{case.identifier}/{branch}"].messages
            assert [m["role"] for m in messages] == ["user", "assistant", "user"]
            assert json.loads(messages[1]["content"]) == case.expected["direct_original"]
