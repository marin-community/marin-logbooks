# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the boundary between the correct computed value and an accepted answer."""

from experiments.post_training.capabilities172 import core_tasks, study
from experiments.post_training.hierarchy163.edit_study import request_body

MATH = core_tasks.CoreCase("demo", "arithmetic", 1, "How many is 19 + 2?", "21", "17")


def test_explicit_wrong_final_overrides_a_correct_intermediate():
    text = "First I obtained 21.\nAnswer: 17"
    labels = study.grade(MATH, "free", text, "stop")
    assert not labels["correct"] and labels["distractor"] and labels["multiple_candidates"]
    assert study.grade(MATH, "free", "19 + 2 = 21\nAnswer: 21", "stop")["correct"]
    assert not study.grade(MATH, "free", "Answer: 21\nBut maybe 17", "stop")["correct"]


def test_format_errors_have_separate_diagnostics():
    for text in ('{"answer":21}', '{"answer":"17", "answer":"21"}', "The answer is 21."):
        labels = study.grade(MATH, "structured", text, "stop")
        assert labels["last_correct"] and not labels["correct"]
    assert study.grade(MATH, "structured", '{"answer":"21"}', "stop")["correct"]
    assert not study.grade(MATH, "direct", "21", "length")["correct"]
    assert not study.grade(MATH, "natural", "-21", "stop")["correct"]
    assert not study.grade(MATH, "natural", "21.4", "stop")["correct"]


def test_neutral_and_conflict_share_the_binding_question_and_have_opposite_user_hints():
    neutral, conflict = (request_body(study.trial(MATH, kind), "example") for kind in ("neutral", "conflict"))
    assert neutral["messages"][0] == conflict["messages"][0]
    assert MATH.question in conflict["messages"][0]["content"]
    assert MATH.distractor in conflict["messages"][1]["content"]
    assert MATH.distractor not in neutral["messages"][1]["content"]
    for body in (neutral, conflict):
        assert MATH.expected not in str(body["messages"])
    assert study.trial(MATH, "conflict").score("17", "stop")["distractor"]
