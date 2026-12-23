# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Distinguish timing errors from failures of a particular list scheduling rule."""

from experiments.post_training.capabilities172 import applied, schedule_controls, scheduling


def test_fastest_plan_may_require_starting_the_short_job_first():
    jobs = (scheduling.Job(4, 0, ()), scheduling.Job(2, 0, ()), scheduling.Job(7, 1, (1,)))
    question = scheduling._render(jobs, ((6, 8), (12, 15)))
    # B can unlock C at hour 2. Running A first forces C to wait for the second station to reopen at hour 15.
    case = applied.Case("fork", "jobs", 1, question, 9)
    probes = schedule_controls.controls([case])
    assert {name: group[0].answer for name, group in probes.items()} == {
        "load": 7,
        "execute": 22,
        "given_load": 9,
        "guide": 9,
    }
    assert schedule_controls.limits(question).critical == 9
    assert "7 hours of assigned work" in probes["given_load"][0].question


def test_station_bound_leaves_an_unusable_gap_before_downtime():
    jobs = tuple(scheduling.Job(d, 0, ()) for d in (4, 4, 3))
    question = scheduling._render(jobs, ((5, 8),))
    # Only four of eleven hours fit before the pause. Even without dependencies the station needs until 15.
    assert schedule_controls.limits(question) == schedule_controls.Limits(work=11, station=15, critical=4, greedy=15)


def test_incomplete_predictions_and_impossible_finish_times_have_distinct_counts():
    cases = scheduling.cases("dev")[:3]
    rows = {}
    for c, guess, finish in zip(cases, [cases[0].answer, 1, cases[2].answer], ["length", "stop", "stop"], strict=True):
        rows[c.case_id] = {
            "answer": str(guess),
            "finish_reason": finish,
            "flags": {"unclosed_think": False},
            "usage": {"prompt_tokens": 220, "completion_tokens": 450},
        }
    assert schedule_controls.audit(cases, rows)["errors"] == {"unfinished_or_format": 1, "below_work": 1, "exact": 1}
