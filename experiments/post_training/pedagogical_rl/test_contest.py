# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from experiments.post_training.pedagogical_rl.contest import Problem


def test_boxed_answer_is_graded_only_after_thinking():
    problem = Problem("fraction", "Compute one half.", r"\frac{1}{2}")
    first = r"<|start_think|>\boxed{0.5}<|end_think|>"
    assert not problem.correct(first, "stop")
    assert not problem.correct(first + r"\boxed{0.4}", "stop")
    assert problem.correct(first + r"\boxed{0.5}", "stop")
    assert not problem.correct(first + r"\boxed{0.5}", "length")


def test_teacher_demonstration_retains_the_generated_answer():
    problem = Problem("sum", "Add two and three.", "5")
    private = "<|start_think|>reference 5<|end_think|>"
    lesson = "<student_thinking>Start at two and count on three.</student_thinking>\n#### 6"
    parsed = problem.lesson(private + lesson, "stop")
    assert parsed is not None
    assert parsed.target() == r"<|start_think|>Start at two and count on three.<|end_think|>\boxed{6}<|eot_id|>"
    assert not problem.correct(parsed.target(), "stop")
    assert problem.lesson(private + lesson, "length") is None
    assert problem.lesson(private + lesson + lesson, "stop") is None
