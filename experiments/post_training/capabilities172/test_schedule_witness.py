# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check matched schedules and separate response costs on synthetic sources."""

from dataclasses import replace

import pytest

from experiments.post_training.capabilities172 import applied, applied_eval, schedule_witness, scheduling, stations


def fixture():
    jobs = (scheduling.Job(4, 0, ()), scheduling.Job(2, 0, ()), scheduling.Job(7, 1, (1,)), scheduling.Job(4, 0, ()))
    question = scheduling._render(jobs, ((6, 8), (12, 15)))
    return [applied.Case("a", "toy", 1, question, 12), applied.Case("b", "toy", 1, question, 12)]


def row(key, answer, finish="stop"):
    return {
        "id": key,
        "answer": answer,
        "finish_reason": finish,
        "flags": {"unclosed_think": False},
        "usage": {"prompt_tokens": 10, "completion_tokens": 20},
    }


def test_same_prompts_and_disjoint_ids_on_development_sources():
    cases = scheduling.cases("dev")
    groups, panels = schedule_witness.build(cases)
    originals = [
        applied_eval.panels(cases)[1],
        stations.plan_for("start_times", groups["start_times"]),
        stations.plan_for("priority", groups["priority"]),
    ]
    for name, panel, original in zip(schedule_witness.PANELS, panels, originals, strict=True):
        assert panel.budget == original.budget
        assert [(t.id, t.messages) for t in panel.tasks] == [(f"{name}/{t.id}", t.messages) for t in original.tasks]
    assert len({t.id for p in panels for t in p.tasks}) == 432


def test_source_paired_success_failures_and_costs():
    groups, _ = schedule_witness.build(fixture())
    rows = {
        "priority/b": row("priority/b", "ABCD"),
        "time/a": row("time/a", "12"),
        "start_times/b": row("start_times/b", "2 0 2 8 12"),
        "time/b": row("time/b", "12"),
        "priority/a": row("priority/a", "BCAD"),
        "start_times/a": row("start_times/a", "0 0 2 8 12"),
    }
    report = schedule_witness.describe(groups, rows)
    overall = report["overall"]
    assert overall["time"]["correct"] == 2
    assert overall["time_and_start_times"]["correct"] == 1
    assert overall["time_and_priority"]["correct"] == 1
    assert overall["time_and_either"]["correct"] == 2
    assert overall["time_and_both"]["failure"] == 2
    assert overall["time_and_either"]["prompt_tokens"] == 60
    assert overall["time_and_either"]["response_tokens"] == 120
    assert report["by_stratum"]["toy/1"]["time_and_either"]["correct"] == 2
    rows["time/a"] = row("time/a", "12", "length")
    assert schedule_witness.describe(groups, rows)["overall"]["time_and_either"]["correct"] == 1
    del rows["time/a"]
    with pytest.raises(ValueError, match="responses"):
        schedule_witness.describe(groups, rows)
    with pytest.raises(ValueError, match="unique"):
        schedule_witness.build([fixture()[0], replace(fixture()[1], case_id="a")])
