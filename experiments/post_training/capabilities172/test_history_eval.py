# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.capabilities172 import booking_history as history
from experiments.post_training.capabilities172 import history_eval


def test_reconstructing_the_previous_count_is_distinct_from_a_calculation_failure():
    cases = history.cases("dev")
    rows = {
        t.identifier: {
            "answer": json.dumps(t.answer),
            "flags": {"unclosed_think": False},
            "finish_reason": "stop",
            "usage": {"prompt_tokens": 21, "completion_tokens": 47},
        }
        for c in cases
        for t in c.tasks.values()
    }
    wrong = cases[0].tasks["both"]
    rows[wrong.identifier]["answer"] = json.dumps(wrong.foils["previous_as_initial"])
    quoted = cases[1].tasks["quoted"]
    rows[quoted.identifier]["answer"] = json.dumps(quoted.foils["previous_price"])
    rows[cases[2].tasks["price"].identifier]["finish_reason"] = "length"
    rows[cases[3].tasks["fresh_both"].identifier]["flags"]["unclosed_think"] = True
    rows[cases[4].tasks["supplied"].identifier]["answer"] = "{}"
    result = history_eval.summarize("dev", rows)
    fields = result["fields"]["all"]
    assert fields["count"]["previous_price"] == 0
    assert fields["both"]["previous_as_initial"] == 1
    assert fields["quoted"]["previous_price"] == 1
    assert fields["price"]["eligible"] == len(cases) - 1
    assert result["changes"]["both_to_explicit"]["wins"] == 1
    assert result["changes"]["both_to_quoted"]["losses"] == 1
    assert result["scores"]["revision"]["correct"] == len(cases) - 3
    assert result["scores"]["all"]["correct"] == len(cases) - 5
    revised = result["given_fresh_and_singles"]["combined"]
    assert (revised["n"], revised["correct"]) == (len(cases) - 2, len(cases) - 4)
    assert revised["response_tokens"] == 2 * 47 * (len(cases) - 2)
    rows.pop(wrong.identifier)
    with pytest.raises(ValueError, match="Incomplete"):
        history_eval.summarize("dev", rows)


def test_only_supplied_revision_discloses_answer_record():
    tasks = {t.id: t.messages for t in history_eval.panel("dev").tasks}
    for case in history.cases("dev"):
        for key, task in case.tasks.items():
            conversation = tasks[task.identifier]
            assert [m["role"] for m in conversation] == (
                ["user"] if key.startswith("fresh_") else ["user", "assistant", "user", "assistant", "user"]
            )
            assert (json.dumps(task.answer) in conversation[-1]["content"]) == (key == "supplied")
