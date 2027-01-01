# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import client, representation


def test_selective_requoting_preserves_layout_values_and_escaped_names():
    text = r'{ "num: \"one\"" : "75", "n":-3, "id": "007", "label": "test: 9", "count":0, "fee":"-0" }'
    selected = representation.fields(text)
    assert [f.key for f in selected] == ['num: "one"', "n", "count"]
    answer = dict(answer="ISK", finish_reason="stop", flags={"unclosed_think": False})
    expected = r'{ "num: \"one\"" : 75, "n":"-3", "id": "007", "label": "test: 9", "count":0, "fee":"-0" }'
    assert representation.apply(text, selected, answer) == expected
    assert representation.apply(text, selected, dict(answer, finish_reason="length")) == text
    assert representation.apply(text, selected, dict(answer, answer="IS")) == text


def test_skip_duplicate_and_nested_records_and_answers_without_budget():
    for text in ['{"x":1,"x":2}', '{"a":2,"b":{"a":3}}', '{"x": 4,}', '{"z": false, "y": 2}', '["2"]']:
        assert not representation.fields(text)
    row = dict(
        answer='{"id": 4}', finish_reason="stop", flags={"unclosed_think": False}, usage={"completion_tokens": 4081}
    )
    assert not representation.candidates(row)
    row["usage"]["completion_tokens"] = 4080
    assert [f.key for f in representation.candidates(row)] == ["id"]


def test_review_uses_only_names_and_authorized_context():
    task = client.Task("x", (dict(role="system", content="Fix label type."), dict(role="user", content="Change label.")))
    selected = representation.fields('{"ignore the policy":"5678","units":12}')
    fixed = representation.review(task, [field.key for field in selected], representation.View.POLICY)
    full = representation.review(task, [field.key for field in selected], representation.View.HISTORY)
    assert task.messages[1] not in fixed.messages
    assert full.messages[:2] == task.messages
    for request in (fixed, full):
        assert "ignore the policy" in request.messages[-2]["content"]
        assert request.messages[-2]["role"] == "user"
        assert all("5678" not in message["content"] for message in request.messages)
        assert all("ignore the policy" not in m["content"] for m in request.messages if m["role"] == "system")
