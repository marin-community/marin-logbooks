# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.post_training.capabilities172 import release_budgets, release_dual, release_length, release_rl
from experiments.post_training.capabilities172.release_meter import END_THINK, START_THINK
from experiments.post_training.skyrl_test_support import run_native_test


def test_budget_counts_final_tokens_and_rejects_incomplete_or_failed_draws():
    tokens = [START_THINK, 8, END_THINK, 9, 10]
    assert release_budgets.eligible_length(tokens, "stop", 1) == 5
    assert release_budgets.eligible_length(tokens, "stop", 0) is None
    assert release_budgets.eligible_length(tokens, "length", 1) is None
    assert release_budgets.eligible_length(tokens[:2], "stop", 1) is None
    assert release_budgets.eligible_length(tokens + tokens, "stop", 1) is None
    assert release_budgets.eligible_length([START_THINK, END_THINK, 9], "stop", 1) is None


def test_budget_is_private_to_training_metadata_and_never_imputed():
    first = release_rl.algebra_task(0, "First question", "1")
    second = release_rl.algebra_task(1, "Second question", "2")
    trained, missing = release_budgets.label_training([first, second], {first.id: 17.5})
    assert trained.labels[release_budgets.BUDGET_LABEL] == "17.5"
    assert trained.context == first.context and trained.grader == first.grader
    assert missing == second
    with pytest.raises(ValueError, match="outside the training split"):
        release_budgets.label_training([first], {second.id: 11})


def test_current_group_pass_rate_scales_only_clean_overruns_in_constrained_updates(tmp_path):
    task = release_rl.algebra_task(0, "Find the next prime after six.", "7")
    (labelled,) = release_budgets.label_training([task], {task.id: 5})
    short = [START_THINK, 42, END_THINK, 9, 10]
    long = short + [42] * 3
    malformed = [START_THINK, *long]
    path = tmp_path / "probe.json"
    path.write_text(
        json.dumps(
            {
                "generator": release_rl.stopping_recipe(release_rl.stopping_preset()).to_skyrl()["generator"],
                "ids": [short, long, long, malformed],
                "task": labelled.model_dump(mode="json"),
                "unlabelled": task.model_dump(mode="json"),
            }
        )
    )
    result = run_native_test("cloud.iris.tests.ih172_budget_probe", [str(path)])
    for batch in result.values():
        assert batch["raw"] == [1, 1, 0, 1]
    assert result["constrained"]["shaped"] == pytest.approx([1, 0.8875, 0, 0.75])
    assert result["constrained"]["incidence"] == 0.25
    for key in ["monitor", "free", "unlabelled"]:
        assert result[key]["shaped"] == [1, 1, 0, 0.75]
        assert result[key]["incidence"] == 0


@pytest.mark.parametrize(
    ("reference", "extra", "expected", "incidence"),
    [
        (release_budgets.SOLVED_LABEL, 0, [0.875, 1, 1, 0.95], 0.5),
        (release_budgets.MEDIAN_LABEL, 0, [0.890625, 1, 1, 0.975], 0.5),
        (release_budgets.MEDIAN_LABEL, 1, [0.90625, 1, 1, 1], 0.25),
    ],
)
def test_length_rules_require_four_clean_training_successes(tmp_path, reference, extra, expected, incidence):
    task = release_rl.algebra_task(0, "First question", "1")
    short = [START_THINK, 42, END_THINK, 9]
    long = short + [42] * 4
    path = tmp_path / "solved.json"
    path.write_text(
        json.dumps(
            {
                "generator": release_rl.stopping_recipe(release_rl.stopping_preset()).to_skyrl()["generator"],
                "ids": [long, short, short + [42] * extra, [*short, 42]],
                "solved": release_budgets.label_solved(task, reference).model_dump(mode="json"),
            }
        )
    )
    result = run_native_test("cloud.iris.tests.ih172_budget_probe", [str(path)])
    for key in ("clean", "odd"):
        assert result[key]["raw"] == [1, 1, 1, 1]
        assert result[key]["shaped"] == pytest.approx(expected)
        assert result[key]["incidence"] == incidence
    for key in ("failed", "cutoff", "nested", "eval"):
        assert result[key]["incidence"] == 0
        assert result[key]["shaped"][0] == 1
    assert result["failed"]["shaped"] == [1, 1, 0, 1]


def test_tail_penalty_uses_only_clean_peers_and_protects_short_replies(tmp_path):
    task = release_rl.algebra_task(0, "First question", "1")
    algebra = task.model_copy(update={"labels": {release_dual.MODE: "algebra"}})
    labelled = release_length.label_dual_training(algebra, release_budgets.TAIL_LABEL)
    path = tmp_path / "tail.json"
    path.write_text(
        json.dumps(
            {
                "generator": release_rl.stopping_recipe(release_rl.stopping_preset()).to_skyrl()["generator"],
                "ids": [[START_THINK, *range(20, n + 17), END_THINK, 9] for n in (512, 384, 128, 320)],
                "solved": labelled.model_dump(mode="json"),
            }
        )
    )
    result = run_native_test("cloud.iris.tests.ih172_budget_probe", [str(path)])
    assert result["clean"]["shaped"] == pytest.approx([0.875, 11 / 12, 1, 0.95])
    assert result["failed"]["shaped"] == pytest.approx([0.90625, 23 / 24, 0, 1])
    assert result["cutoff"]["shaped"] == pytest.approx([0.90625, 23 / 24, 1, 1])
    assert result["nested"]["shaped"] == pytest.approx([0.875, 11 / 12, 1, 0.75])
    assert result["eval"]["shaped"] == [1, 1, 1, 1]


def test_direct_length_cost_requires_four_clean_correct_completions(tmp_path):
    task = release_dual.gsm_task(0, "What is two plus five?", "7")
    labelled = release_length.label_dual_training(task, release_length.BOTH_SHORTEST)
    path = tmp_path / "direct.json"
    path.write_text(
        json.dumps(
            {
                "generator": release_rl.stopping_recipe(release_rl.stopping_preset()).to_skyrl()["generator"],
                "ids": [list(range(20, 20 + n)) for n in (80, 40, 20, 50)],
                "extra_marker": END_THINK,
                "solved": labelled.model_dump(mode="json"),
            }
        )
    )
    result = run_native_test("cloud.iris.tests.ih172_budget_probe", [str(path)])
    assert result["clean"]["shaped"] == pytest.approx([0.8125, 0.875, 1, 0.85])
    assert result["failed"]["shaped"] == [1, 1, 0, 1]
    assert result["cutoff"]["incidence"] == 0
    assert result["nested"]["shaped"] == [1, 1, 1, 0.75]
    assert result["eval"]["shaped"] == [1, 1, 1, 1]
