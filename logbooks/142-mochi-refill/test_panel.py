# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import numpy as np
import pytest

from .panel import Panel, contrast, matched_recipe, summaries


def test_equal_families_and_paired_missing_score_bounds():
    families = {"a": "small", "b": "large", "c": "large"}
    data = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, np.nan]])
    result = contrast(data, families, [-1, 1], draws=200)
    assert result["matched"] == 2 and result["mean"] == 0
    assert result["ci95"] == [0, 0]  # one observed change per family
    assert result["bounds"] == [0, 0.25]
    # A missing midpoint has no bearing on the pre/post change.
    assert contrast(data, families, [1, 0], draws=100)["matched"] == 3


def test_matched_tokens_and_cost_with_different_final_exposures():
    def panel(name, limit, k, tokens, final, cost):
        return Panel(
            name,
            {},
            {"a": "one", "b": "two"},
            [0, 16, 32],
            [0, tokens // 2, tokens],
            np.array([[0.0, 0.0], [final / 2, final / 2], [final, final]]),
            cost,
            {},
            dict(limit=limit, top_k=k, dispatch=8),
        )

    a = panel("a", 8, 0, 100, 0.5, 500)
    b = panel("b", 16, 0, 200, 1.0, 1000)
    c = panel("c", 8, 8, 100, 0.25, 500)
    d = panel("d", 16, 8, 100, 0.75, 500)
    result = summaries([a, b, c, d], draws=50)
    assert result["target_tokens"] == [50, 100]
    gap = result["high_minus_low"]
    assert gap["final_observed"]["mean"] == 50
    assert gap["final_equal_tokens"]["mean"] == gap["per_1000_gb200h"]["mean"] == 0
    assert result["interaction"]["final_equal_tokens"]["mean"] == 50
    assert result["centered_minus_plain_high"]["final_equal_tokens"]["mean"] == 25
    assert result["centered_minus_plain_low"]["final_equal_tokens"]["mean"] == -25
    incomplete = summaries([a, b, c], draws=50)
    assert incomplete["centered_minus_plain_low"]["final_equal_tokens"]["mean"] == -25
    assert incomplete["score_gap_centered_minus_plain_low"]["before_training"]["mean"] == 0
    assert {"high_minus_low_centered", "interaction", "centered_minus_plain_high"}.isdisjoint(incomplete)
    with pytest.raises(AssertionError):
        summaries([a, b, d], draws=50)
    with pytest.raises(AssertionError):
        summaries([a, b, replace(c, settings=a.settings)], draws=50)
    start = b.scores.copy()
    start[0, :] = 0.25
    shifted = summaries([a, replace(b, scores=start)], draws=50)
    direct = shifted["score_gap_high_minus_low"]
    assert direct["before_training"]["mean"] == 25
    assert direct["final_equal_tokens"]["mean"] == 0
    assert shifted["high_minus_low"]["final_equal_tokens"]["mean"] == -25
    with pytest.raises(AssertionError):
        summaries([a, replace(b, families={"a": "one", "c": "two"})])
    with pytest.raises(AssertionError):
        summaries([a, replace(b, settings={**b.settings, "dispatch": 16})])


def test_only_verified_runtime_ids_can_differ():
    def config(name):
        parent = "/test/" + name
        return dict(
            run=dict(id=name, attempt_id=name, coordinator_iris_job_id=parent),
            skyrl=dict(
                runtime=dict(
                    run_id=name,
                    attempt_id=name,
                    coordinator_iris_job_id=parent,
                    iris_job_id=parent + "/child",
                    input_artifacts={"data": "tasks"},
                ),
                trainer=dict(rollout_buffer=dict(max_staleness_steps=8)),
                generator=dict(sampling_params=dict(logprobs=0)),
            ),
        )

    a, b = config("a"), config("b")
    b["skyrl"]["runtime"]["run_index"] = None
    assert matched_recipe(a) == matched_recipe(b)
    b["skyrl"]["runtime"]["input_artifacts"] = {"data": "different"}
    assert matched_recipe(a) != matched_recipe(b)
    a["skyrl"]["runtime"]["attempt_id"] = "bad"
    with pytest.raises(AssertionError):
        matched_recipe(a)
