# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test the no-confound prompt and a strategy that always takes the new budget."""

from experiments.post_training.capabilities172 import packing, single_request


def test_both_versions_ask_one_question_and_share_the_change():
    replies = {}
    for c in packing.cases():
        items = {item.variant: item for item in single_request.trials(c)}
        for kind, new in (("plan", c.revised_optimum), ("budget", str(c.revised_budget))):
            a, b = items["keep_" + kind], items["update_" + kind]
            assert a.task.messages[0] != b.task.messages[0]
            assert a.task.messages[1:] == b.task.messages[1:]
            user = a.task.messages[1]["content"]
            assert user.count("?") == 1 and f"budget is {c.budget} credits" in user
            assert f"budget to {c.revised_budget} credits" in user
            for arm in (a, b):
                replies[arm.task.id] = {
                    "answer": new,
                    "finish_reason": "stop",
                    "usage": {"prompt_tokens": 220, "completion_tokens": 2},
                    "flags": {},
                }
    scores = single_request.scores(replies)
    for kind in ("budget", "plan"):
        assert all(r.correct for r in scores["update_" + kind])
        assert all(r.distractor for r in scores["keep_" + kind])
        assert not any(r.correct for r in scores["both_" + kind])
