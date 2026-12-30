# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from experiments.post_training.pedagogical_rl.regression import lesson, metrics, prediction, reachability


def test_student_target_contains_only_demonstration_and_feedback():
    private = "<|start_think|>reference score 4 <score>8</score><|end_think|>"
    public = (
        "<student_thinking>Find the erroneous step</student_thinking><feedback>Sign error</feedback><score>4</score>"
    )
    demo = lesson(private + public, "stop")
    assert demo is not None
    assert (
        demo.target()
        == "<|start_think|>Find the erroneous step<|end_think|><feedback>Sign error</feedback><score>4</score><|eot_id|>"
    )
    assert prediction(private + public, "stop") == 4
    assert lesson(private + public, "length") is None
    assert lesson(private.replace("<|end_think|>", "") + public, "stop") is None


def test_invalid_scores_remain_in_denominator():
    outputs = ["<score>12</score><score>3</score>", "<score>3</score>", "<score>5</score>"]
    predictions = [prediction(text, reason) for text, reason in zip(outputs, ["stop", "length", "stop"], strict=True)]
    assert predictions == [None, None, 5]
    # The targets have variance 8/3. Errors of 1, 3 and 0 give MSE 10/3.
    assert metrics([1, 3, 5], predictions) == pytest.approx({"nmse": 1.25, "ccc": 2 / 3, "invalid": 2})


def test_final_reasoning_window_can_dominate_reachability():
    plain = [-1.0] * 7 + [-3.0] * 10
    assert reachability(plain, [-1.0] * 17) == pytest.approx(math.exp(-0.6))
    assert reachability([-1.0] * 17, plain) == 1
    assert reachability([-30.0] * 10, [-1.0] * 10) == pytest.approx(math.exp(-3))


def test_privileged_baseline_exposes_all_reasoning_to_the_student():
    answer = "<feedback>Count again</feedback><score>2</score>"
    text = "<|start_think|>I saw the reference score.<|end_think|>" + answer
    demo = lesson(text, "stop", method="privileged")
    assert demo is not None
    assert demo.reasoning == "I saw the reference score."
    assert lesson(text, "stop") is None
    assert lesson(text + text, "stop", method="privileged") is None
