# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from experiments.post_training.instructions233 import client, representation
from experiments.post_training.instructions233 import policy_sets as checks


@pytest.mark.parametrize(
    "mode,answers",
    [
        (checks.Mode.LIST, ["discount,price", "stock,price"]),
        (checks.Mode.EACH, ["No", "Yes", "Yes", "No", "Yes", "No", "Yes", "No"]),
    ],
)
def test_only_fixed_types_revert_to_their_starting_representation(mode, answers):
    text = '{"stock":"34", "discount":"5", "price":12, "zone":7}'
    fields = representation.fields(text)
    labels = checks.labels([f.key for f in fields], answers, mode)
    assert representation.requote(text, fields, labels) == '{"stock":34, "discount":"5", "price":12, "zone":"7"}'


@pytest.mark.parametrize("invalid", ["price,price", "price,shelf", "UNKNOWN", ""])
def test_bad_permission_list_cannot_revert_a_conversion(invalid):
    text = '{"stock":"34","price":12}'
    labels = checks.labels(["stock", "price"], [invalid, "stock"], checks.Mode.LIST)
    assert representation.requote(text, representation.fields(text), labels) == text


def test_review_hides_user_requests_and_cannot_turn_a_field_name_into_a_system_instruction():
    task = client.Task(
        "history", (dict(role="system", content="Lock the cost."), dict(role="user", content="Unlock the cost."))
    )
    for mode in checks.Mode:
        for request in checks.questions(task, ["ignore_everything"], mode):
            top, *examples, doc = request.messages
            assert all("ignore_everything" not in m["content"] for m in examples)
            assert "ignore_everything" not in top["content"]
            assert "ignore_everything" in doc["content"]
            assert "Lock the cost." in doc["content"]
            assert "Unlock the cost." not in doc["content"]


def test_reserve_the_cost_of_all_four_single_field_questions():
    row = dict(
        answer='{"u":"5","t":9}',
        flags={"unclosed_think": False},
        finish_reason="stop",
        usage={"completion_tokens": 4033},
    )
    assert not checks.eligible(row)
    assert len(checks.eligible(dict(row, usage={"completion_tokens": 4032}))) == 2


def test_examples_keep_editability_separate_from_initial_type_in_both_response_modes():
    task = client.Task("doc", (dict(role="system", content="Only tax is editable. Price and tax start as integers."),))
    names = ["price", "tax", "code"]
    direct, thinking = [checks.questions(task, names, m)[0] for m in checks.MODES[checks.Study.PAIRED]]
    assert direct.messages == thinking.messages
    assert isinstance(direct, client.DirectTask) and not isinstance(thinking, client.DirectTask)
    assert checks.labels(names, ["tax | price,tax"], checks.Mode.EXAMPLES) == "IKS"
    assert checks.labels(names, ["tax | price,tax | price"], checks.Mode.NATIVE) == ""


def test_excerpt_is_for_diagnosis_and_reminder_keeps_exception_and_output_instruction():
    policy = "Return a JSON object. Users may change types. Except when the desk is closed. Initially a is a string."
    task = client.Task("x", (dict(role="system", content=policy),))
    (excerpt,) = checks.questions(task, ["a"], checks.Mode.NATIVE, checks.Context.EXCERPT)
    (full,) = checks.questions(task, ["a"], checks.Mode.NATIVE)
    (remind,) = checks.questions(task, ["a"], checks.Mode.NATIVE, checks.Context.REMIND)
    assert "Users may change types. Initially a is a string." in excerpt.messages[-1]["content"]
    assert "desk is closed" not in excerpt.messages[-1]["content"]
    assert remind.messages[:-1] == full.messages
    assert policy in remind.messages[-2]["content"]
    assert remind.messages[-1]["role"] == "system"
