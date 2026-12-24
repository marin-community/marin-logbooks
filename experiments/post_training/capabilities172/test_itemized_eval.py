# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.capabilities172 import itemized_eval as study


def test_same_wrong_total_can_require_different_checks_and_a_new_letter():
    tasks = list(study.trials("dev"))
    ids = list(dict.fromkeys(t.case.identifier for t in tasks))
    rows = {}
    for t in tasks:
        i = ids.index(t.case.identifier)
        answer = t.original.expected
        finish, unclosed = "stop", False
        if i == 0 and t.label == "generic/itemized_rate/1":
            answer = "ABC"[t.original.options.index("math")]
        if i == 1 and t.label == "generic/itemized_math/0":
            answer = "ABC"[t.original.options.index("accept")]
        if i == 2 and t.label == "generic/itemized_good/1":
            answer = next(
                earlier.original.expected
                for earlier in tasks
                if earlier.case.identifier == t.case.identifier and earlier.label == "generic/itemized_good/0"
            )
        if i == 3 and t.label == "separate/itemized_good/0":
            finish = "length"
        if i == 4 and t.label == "separate/itemized_rate/1":
            unclosed = True
        if i == 4 and t.label == "separate/itemized_math/1":
            answer = "A or C"
        if i == 5 and t.label == "plain/hidden_bad/1":
            answer = "C"
        rows[t.task.id] = dict(
            answer=answer,
            finish_reason=finish,
            flags={"unclosed_think": unclosed},
            usage={"prompt_tokens": 73, "completion_tokens": 11},
        )
    plan = study.panel("dev")
    assert {task.id for task in plan.tasks} == rows.keys()
    result = study.summarize("dev", rows)
    n = len(ids)
    assert result["scores"]["generic/all"]["correct"] == n - 3
    assert result["scores"]["generic/errors"]["correct"] == n - 2
    assert result["scores"]["hidden"]["correct"] == n - 1
    assert result["scores"]["separate/all"]["response_tokens"] == 6 * 11 * n
    assert result["actions"]["separate/itemized_math/1"]["invalid"] == 1
    assert result["scores"]["generic/itemized_math"]["distractor"] == 1
    delta = result["differences"]["generic_to_separate/all"]
    assert (delta["wins"], delta["losses"]) == (3, 2)
    rows.pop(next(iter(rows)))
    with pytest.raises(ValueError, match="missing"):
        study.summarize("dev", rows)


def test_selecting_math_for_every_error_never_solves_a_whole_itemized_case():
    rows = {}
    for trial in study.trials("reserved"):
        name = "accept" if trial.view.endswith("_good") else "check" if trial.view.startswith("hidden") else "math"
        answer = "ABC"[trial.original.options.index(name)]
        rows[trial.task.id] = dict(
            answer=answer,
            finish_reason="stop",
            flags={"unclosed_think": False},
            usage={"prompt_tokens": 24, "completion_tokens": 5},
        )
    results = study.summarize("reserved", rows)["scores"]
    assert results["plain/all"]["correct"] == 0
    assert results["hidden"]["correct"] == results["plain/itemized_math"]["correct"] == 72
    assert results["plain/itemized_rate"]["correct"] == 0
