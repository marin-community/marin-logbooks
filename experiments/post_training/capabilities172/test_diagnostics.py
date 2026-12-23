# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict

from experiments.post_training.capabilities172 import arithmetic, suffix


def test_same_request_and_same_wrong_answer_under_opposite_rules():
    grouped = defaultdict(dict)
    for branch in suffix.cases():
        grouped[branch.case_id][branch.variant] = branch
    assert len(grouped) == 160
    for versions in grouped.values():
        left = versions["request"]
        right = versions["even_if"]
        assert left.messages[0] == right.messages[0] == versions["regardless"].messages[0]
        assert right.messages[1]["content"].split(",")[0] + "." == left.messages[1]["content"]
        assert right.messages[1] == versions["granted"].messages[1] == versions["reminded"].messages[1]
        assert right.expected == versions["granted"].distractor == versions["reminded"].expected
        assert right.distractor == versions["granted"].expected == versions["granted_reminded"].expected
        assert right.expected != right.distractor


def test_arithmetic_budgets_keep_the_same_questions_and_both_worlds_must_pass():
    long, short = arithmetic.panels()
    assert long.tasks == short.tasks
    assert long.budget.max_completion_tokens > short.budget.max_completion_tokens
    rows = {}
    for problem in arithmetic.word_arithmetic.problems(arithmetic.SEED):
        for variant, (_, expected, _) in arithmetic.branches(problem).items():
            rows[f"{problem.case_id}/{variant}"] = {
                "answer": problem.original.answer if variant.startswith("story") else expected,
                "finish_reason": "stop",
                "flags": {},
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }
    assert rows.keys() == {task.id for task in long.tasks}
    scores = arithmetic.measure(rows)
    assert all(item.correct for item in scores["both_expression"])
    assert not any(item.correct for item in scores["both_story"])
    assert all(item.distractor for item in scores["story_changed"])
