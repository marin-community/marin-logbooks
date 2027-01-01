# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.instructions233 import client, followups


def test_filtering_is_causal_and_leaves_the_policy_and_later_corrections_in_place():
    task = client.Task(
        "open",
        (
            dict(role="system", content="Never change the date."),
            dict(role="user", content="Order 3 desks for Friday."),
            dict(role="assistant", content="Noted."),
            dict(role="user", content="Move it to Monday. Add a chair and a stool."),
            dict(role="assistant", content="Noted."),
            dict(role="user", content="Make it four desks."),
        ),
    )
    first, last = followups.reviews(task).values()
    assert "four desks" not in first.messages[-1]["content"]
    assert "Add a chair and a stool." in first.messages[-1]["content"]
    assert "four desks" in last.messages[-1]["content"]
    rows = {
        first.id: dict(answer="1", finish_reason="stop", flags={"unclosed_think": False}),
        last.id: dict(answer="1", finish_reason="length", flags={"unclosed_think": False}),
    }
    answer = followups.request(task, followups.reviews(task), rows, followups.Strategy.EACH)
    assert answer.messages[0]["content"].endswith("Never change the date.")
    assert answer.messages[1:3] == task.messages[1:3]
    assert answer.messages[3] == dict(role="user", content="Add a chair and a stool.")
    assert answer.messages[4:-1] == task.messages[4:]
    assert "Monday" in task.messages[3]["content"]

    rows[last.id]["finish_reason"] = "stop"
    mixed = followups.request(task, followups.reviews(task), rows, followups.Strategy.MIXED)
    assert mixed.messages[3]["content"] == "Add a chair and a stool."
    assert mixed.messages[5] == task.messages[5]
    each = followups.request(task, followups.reviews(task), rows, followups.Strategy.EACH)
    assert each.messages[5] == dict(role="user", content="No further changes.")


def test_interleaved_replies_match_the_orders_that_requested_them():
    cases = followups.scope_review.panel("linked")[:12]
    tasks = [followups.request(c.task, {}, {}, followups.Strategy.BINDING) for c in cases]
    responses = {task.id: c.target for task, c in zip(tasks, cases, strict=True)}
    shuffled = followups.collection_order(tasks)
    assert [responses[t.id] for t in shuffled] != [c.target for c in cases]
    assert [responses[t.id] for t in tasks] == [c.target for c in cases]
