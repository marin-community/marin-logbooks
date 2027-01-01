# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import contracts, scope_review


def test_partial_conversion_rejected_and_quantity_decisions_stay_grouped():
    cases = scope_review.panel("snowball")[:4]
    unit = scope_review.Unit.FRAGMENT
    rows = {}
    for case in cases:
        task = scope_review.review(case.task, unit)
        parts = scope_review.split(scope_review.first_update(case.task)[-1]["content"], unit)
        assert "and" not in parts[-2].split() and parts[-1].endswith("to an integer.")
        last = scope_review.split(scope_review.first_update(case.task)[-1]["content"], scope_review.Unit.SENTENCE)[-1]
        assert last == f"{parts[-2]} and {parts[-1]}"
        answer = "0" if case.schema == contracts.Schema.REVISE else f"{len(parts)-1},{len(parts)}"
        rows[task.id] = dict(
            answer=answer, finish_reason="stop", flags={"unclosed_think": False}, usage={"completion_tokens": 3}
        )
    assert scope_review.decisions(cases, rows, unit)["groups"] == 1
    row = rows[scope_review.review(cases[0].task, unit).id]
    row["answer"] = row["answer"].split(",")[0]
    counts = scope_review.decisions(cases, rows, unit)
    assert counts["partial"] == 1 and counts["groups"] == 0 and counts["lock"] == 1
    row["finish_reason"] = "length"
    assert scope_review.decisions(cases, rows, unit)["unfinished"] == 1
