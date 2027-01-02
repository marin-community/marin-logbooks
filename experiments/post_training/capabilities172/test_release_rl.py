# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from skyrlrecipe import sections
from taskcompendium.models import verifyit_spec
from verifyit.modes.grade_math import grade_math_text_candidate

from experiments.post_training.capabilities172 import materialize, release_practice, release_rl
from experiments.post_training.rl_presets import Training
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


def test_stopping_split_accommodates_one_live_batch_but_not_three():
    preset = release_rl.stopping_preset()
    workload = preset.recipe.layout.workload
    assert isinstance(workload, Training)
    batch_size = workload.plan.train_batch_size
    available = release_practice.TRAIN_COUNTS["algebra"] - materialize.SMOKE_ROWS
    buffer = release_rl.stopping_recipe(preset).trainer.rollout_buffer
    release_rl.check_prompt_pool(batch_size, buffer, available)
    with pytest.raises(ValueError, match="385 distinct training prompts"):
        release_rl.check_prompt_pool(batch_size, sections.RolloutBuffer(max_staleness_steps=2), available)


def test_shorter_training_rollouts_preserve_prompt_capacity_and_monitor():
    preset = release_rl.stopping_preset()
    baseline = release_rl.stopping_recipe(preset).to_skyrl()
    shorter = release_rl.stopping_recipe(preset, rollout_tokens=2048).to_skyrl()
    original = baseline.pop("context_budget")
    reduced = shorter.pop("context_budget")
    assert reduced["max_new_tokens_per_turn"] == 2048
    prompt_tokens = original["request_window_tokens"] - original["max_new_tokens_per_turn"]
    assert reduced["request_window_tokens"] == prompt_tokens + 2048
    assert shorter == baseline
