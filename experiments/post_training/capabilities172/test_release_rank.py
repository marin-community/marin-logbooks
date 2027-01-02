# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from experiments.post_training.capabilities172.release_rank import Cell, panel, rank_draws, ranks
from experiments.post_training.capabilities172.release_sensitivity import task_ranks
from experiments.post_training.capabilities172.release_usage import parse_record, summary


def cell(model: str, task: str, score: float) -> dict[str, str]:
    return dict(
        model=model, benchmark=task, score=str(score), adjusted_sem="0", sem="0", trial_count="100", source="fixture"
    )


def test_tied_tasks_get_midrank_after_aligning_models():
    data = [
        cell("A", "math", 0.5),
        cell("B", "code", 0.8),
        cell("B", "math", 0.5),
        cell("A", "code", 0.6),
    ]
    inputs = panel(data, ["math", "code"])
    # Both rank 1.5 on math. B wins code.
    assert ranks(list(inputs.values()), np.array([22.0, 23.0])) == [1.75, 1.25]


@pytest.mark.parametrize("tasks", [["math"], ["math", "math"], ["math", "extra"]])
def test_incomplete_or_repeated_tasks_cannot_replace_the_release(tasks):
    with pytest.raises(ValueError, match=r"Benchmark mismatch|duplicate cell"):
        panel([cell("A", task, 0.6) for task in tasks], ["math", "code"])


def test_task_contributions_preserve_clipped_ties_and_release_slot():
    models = [
        [Cell(0.5, 0), Cell(1, 0), Cell(0, 0.1)],
        [Cell(0.5, 0), Cell(0.3, 0), Cell(0, 0.1)],
        [Cell(0.5, 0), Cell(0.3, 0), Cell(0.4, 0.05)],
    ]
    tasks = task_ranks(models, 1)
    assert np.all(tasks[:, 0] == 2)
    assert np.all(tasks[:, 1] == 2.5)
    assert np.any(tasks[:, 2] == 2.5)
    original = rank_draws(models, np.array([21.0, 22.0, 23.0]))
    np.testing.assert_array_equal(tasks.mean(axis=1), original[:, 1])


def test_usage_keeps_failed_window_separate_and_missing_reasoning_unknown():
    def record(run, status, metrics):
        return json.dumps(
            dict(
                results_path=f"{run}/results",
                run_id=run,
                model=dict(location="release", config=dict(location="release")),
                jobs={"inference": "shared"},
                status=status,
                inference_metrics=dict(wall_time_seconds=1, **metrics),
            )
        ).encode()

    first = record("a", "succeeded", dict(generation_tokens=101, reasoning_tokens=0))
    other = record("b", "infra_failed", dict(generation_tokens=22))
    result = summary(
        {"one": parse_record(first, "a/results", "release"), "two": parse_record(other, "b/results", "release")}
    )
    assert result["by_status"] == {"succeeded": 101, "infra_failed": 22}
    assert result["distinct_inference_jobs"] == 1
    assert result["with_reasoning_count"] == 1
    with pytest.raises(ValueError, match="match result"):
        parse_record(first, "b/results", "release")
    with pytest.raises(ValueError, match="model"):
        parse_record(first, "a/results", "other")
