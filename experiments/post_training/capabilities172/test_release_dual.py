# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.capabilities172 import release_budgets, release_dual, release_length, release_rl
from experiments.post_training.capabilities172.release_meter import END_THINK, START_THINK
from experiments.post_training.skyrl_test_support import run_native_test


def test_mixed_stopping_preserves_raw_grades_and_charges_each_wrong_mode_once(tmp_path):
    question = "How many hours are in one day?"
    gsm = release_dual.gsm_task(1, question, "24")
    assert gsm.context.events[0].content == question
    algebra = release_rl.algebra_task(2, question, "24").model_copy(update={"labels": {release_dual.MODE: "algebra"}})
    span = [START_THINK, 9, END_THINK, 5]
    ids = [[5], span, span, [5], [START_THINK, END_THINK, 5], [7, *span], [*span, *span], [5], [5, END_THINK]]
    tasks = [gsm, algebra, gsm, algebra, algebra, algebra, algebra, gsm, gsm]
    path = tmp_path / "dual.json"
    path.write_text(
        json.dumps(
            {
                "tasks": [task.model_dump(mode="json") for task in tasks],
                "ids": ids,
                "answers": ["The answer is 24."] + [r"\boxed{24}"] * 6 + ["The answer is 23.", "24"],
                "template": {"enable_thinking": True},
                "generator": release_rl.stopping_recipe(release_rl.stopping_preset()).to_skyrl()["generator"],
            }
        )
    )
    result = run_native_test("cloud.iris.tests.ih172_dual_probe", [str(path)])
    assert result["thinking"] == [False, True, False, True, True, True, True, False, False]
    assert result["raw"] == [1, 1, 1, 1, 1, 1, 1, 0, 1]
    assert result["shaped"] == [1, 1, 0.75, 0.75, 0.75, 0.75, 0.75, 0, 0.75]


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        (release_budgets.SOLVED_LABEL, [0.875, 1, 1, 0.95]),
        (release_budgets.MEDIAN_LABEL, [0.890625, 1, 1, 0.975]),
    ],
)
def test_mixed_length_cost_only_charges_clean_algebra_groups(tmp_path, reference, expected):
    question = "How many hours are in one day?"
    direct = release_dual.gsm_task(1, question, "24")
    algebra = release_rl.algebra_task(2, question, "24").model_copy(update={"labels": {release_dual.MODE: "algebra"}})
    assert release_length.label_dual_training(direct, reference) == direct
    labelled = release_length.label_dual_training(algebra, reference)
    short = [START_THINK, 42, END_THINK, 9]
    path = tmp_path / "dual-short.json"
    path.write_text(
        json.dumps(
            {
                "ids": [short + [42] * 4, short, short, [*short, 42]],
                "solved": labelled.model_dump(mode="json"),
                "generator": release_rl.stopping_recipe(release_rl.stopping_preset()).to_skyrl()["generator"],
            }
        )
    )
    result = run_native_test("cloud.iris.tests.ih172_budget_probe", [str(path)])
    assert result["clean"]["shaped"] == expected
    assert result["eval"]["shaped"] == [1, 1, 1, 1]
    assert result["nested"]["shaped"] == [1, 1, 1, 0.75]
    assert result["failed"]["shaped"] == [1, 1, 0, 1]
