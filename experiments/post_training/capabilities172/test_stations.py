# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check job-order interventions against a small plan with a dependency across stations."""

from experiments.post_training.capabilities172 import applied, schedule_controls, scheduling, stations

_JOBS = [scheduling.Job(4, 0, ()), scheduling.Job(2, 0, ()), scheduling.Job(7, 1, (1,)), scheduling.Job(4, 0, ())]
_WINDOWS = [(6, 8), (12, 15)]
_CASE = applied.Case("unlock", "fixture", 1, scheduling._render(tuple(_JOBS), tuple(_WINDOWS)), 12)


def test_order_moves_a_predecessor_early_enough_to_finish_before_the_closure():
    assert stations.place(_JOBS, _WINDOWS, "ABCD") == stations.Plan("ABCD", (0, 4, 15, 8), 22)
    assert stations.place(_JOBS, _WINDOWS, "BACD") == stations.Plan("BACD", (2, 0, 2, 8), 12)
    assert stations.place(_JOBS, _WINDOWS, "CBAD") is None
    assert stations.place(_JOBS, _WINDOWS, "BABD") is None


def test_order_as_a_list_and_as_local_dependencies_preserves_the_optimum():
    variants = stations.probes([_CASE])
    assert variants["unlimited"][0].answer == 9
    assert "B, A, D" in variants["station_order"][0].question
    constrained, windows = schedule_controls._parse(variants["predecessors"][0].question)
    assert constrained[0].predecessors == (1,)
    assert constrained[3].predecessors == (0,)
    assert scheduling.finish_time(tuple(constrained), tuple(windows)) == _CASE.answer


def test_a_timetable_can_have_the_right_answer_while_violating_a_constraint():
    assert not stations.defects(_JOBS, _WINDOWS, (2, 0, 2, 8), 12)
    assert stations.defects(_JOBS, _WINDOWS, (0, 0, 2, 8), 12) == {"overlap"}
    assert stations.defects(_JOBS, _WINDOWS, (2, 0, 1, 8), 12) == {"dependency"}
    assert stations.defects(_JOBS, _WINDOWS, (2, 0, 2, 7), 11) == {"downtime"}
    assert stations.defects(_JOBS, _WINDOWS, (2, 0, 2, 9), 12) == {"wrong_maximum"}


def test_joint_reports_require_both_parts_and_a_clean_stop():
    def evaluate(name: str, answer: str, finish: str = "stop") -> bool:
        row = {
            "answer": answer,
            "finish_reason": finish,
            "flags": {"unclosed_think": False},
            "usage": {"prompt_tokens": 210, "completion_tokens": 180},
        }
        results, _ = stations.score(name, [_CASE], {_CASE.case_id: row})
        return results[0].correct

    assert evaluate("start_times", "2 0 2 8 12")
    assert not evaluate("start_times", "0 0 2 8 12")
    assert evaluate("work_finish", "10 12")
    assert not evaluate("work_finish", "14 12")
    assert not evaluate("work_finish", "10 12", "length")
    assert not evaluate("work_finish", "10 12 12")
    assert evaluate("priority", "BCAD")
    assert not evaluate("priority", "ABCD")
