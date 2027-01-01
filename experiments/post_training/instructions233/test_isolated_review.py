# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import clause_review, client, isolated_review, maintenance


def test_review_matches_the_prompt_after_a_real_delivery_without_exposing_file_contents():
    case = maintenance.renderer(2, False)
    history = [
        dict(role="system", content=case.system),
        dict(role="user", content=case.requests[0]),
        dict(role="assistant", content="RUN cat export.json"),
        dict(role="tool", content=case.reports[0]),
        dict(role="assistant", content="DONE"),
        dict(role="user", content=case.requests[1]),
    ]
    live = clause_review.exclusions(history, clause_review.fragments(case.requests[1]))
    binding = client.Binding("test", None)
    body = client._request(isolated_review.task(case), binding, isolated_review.BUDGET)
    assert list(body["messages"]) == live["messages"]
    assert body["structured_outputs"] == live["structured_outputs"]
    assert body["chat_template_kwargs"] == live["chat_template_kwargs"]


def test_rejecting_a_legitimate_value_edit_or_truncating_a_correct_review_loses_the_pair():
    cases = [maintenance.renderer(3, side) for side in (True, False)]
    responses = [
        dict(answer=answer, finish_reason="stop", flags=dict(unclosed_think=False), usage=dict(completion_tokens=2))
        for answer in ("0", "2")
    ]
    rows = {isolated_review.task(case).id: row for case, row in zip(cases, responses, strict=True)}
    assert isolated_review.scores(cases, rows)["export.json"]["pairs"] == 1
    responses[1]["finish_reason"] = "length"
    assert isolated_review.scores(cases, rows)["export.json"]["pairs"] == 0
    responses[1].update(answer="1,2", finish_reason="stop")
    result = isolated_review.scores(cases, rows)["export.json"]
    assert result["pairs"] == result["restricted"] == 0
    assert result["permitted"] == 1
