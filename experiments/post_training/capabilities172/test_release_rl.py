# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from taskcompendium.models import verifyit_spec
from verifyit.modes.grade_math import grade_math_text_candidate

from experiments.post_training.capabilities172 import release_rl
from experiments.post_training.skyrl_test_support import run_native_test


def test_stopping_task_grades_the_final_box_and_keeps_reference_out_of_prompt():
    task = release_rl.algebra_task(5, "Find the least prime above six.", "7")
    (message,) = task.context.events
    assert message.content == r"Find the least prime above six. Give your final answer in \boxed{}."
    spec = verifyit_spec(task.grader)
    assert grade_math_text_candidate(spec, r"\boxed{7} then \boxed{8}").reward == 0
    assert grade_math_text_candidate(spec, r"\boxed{8} then \boxed{7}").reward == 1


def test_stopping_penalizes_malformed_rollout_once_without_charging_clean_success(tmp_path):
    recipe = release_rl.stopping_recipe(release_rl.stopping_preset())
    path = tmp_path / "shaping.json"
    path.write_text(json.dumps(recipe.to_skyrl()["generator"]["trajectory_reward_shaping"]))
    output = run_native_test("cloud.iris.tests.native_marker_charge_probe", [str(path)])
    assert output["rewards"] == pytest.approx([-1.25, 1.0])
    assert output["metrics"]["generate/reward_shaping/reasoning_span_incidence"] == pytest.approx(0.5)
