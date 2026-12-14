# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from .outcomes import load, peak, proof_result
from .overlap import shared


def test_matching_rows_can_move_across_updates():
    a = {"x": (1, 100), "y": (1, 10), "z": (5, 22)}
    b = {"x": (4, 310), "w": (1, 27), "z": (5, 31)}
    result = shared(a, b)
    assert result["shared"] == 2
    assert result["same_update"] == result["exclusive_per_arm"] == 1
    assert result["first_positions"] == {"shared": 122, "exclusive": 10}
    assert result["second_positions"] == {"shared": 341, "exclusive": 27}
    assert result["absolute_step_difference"]["p95"] == 3
    assert shared({"x": (1, 8)}, {"b": (2, 4)})["absolute_step_difference"]["p50"] is None


def test_timing_boundaries():
    intervals = [(1, 1), (2, 1), (4, 2), (3, 0)]
    assert peak(intervals) == 1
    assert peak(intervals, 10) == 4


def test_proof_evidence_only_includes_known_outcomes():
    process = dict(exit_code=0, stderr=dict(text='log\n{"status":"accepted"}\n'))
    row = dict(outcome=dict(status="graded"), grades=[dict(source="task_grading", score=1.0, process=process)])
    assert proof_result(row) == "accepted"
    process["stderr"]["text"] = '{"status":"unexpected text"}'
    assert proof_result(row) == "unknown_status"
    process["exit_code"] = 1
    assert proof_result(row) == "missing_status"
    assert proof_result(dict(outcome=dict(status="submission_failure"))) == "submission_failure"


def test_tool_overlap_counts_setup_without_double_counting_attempts():
    def row(group, seconds, end):
        return dict(
            group_id=group,
            finished_at_ms=end * 1000,
            metrics=[dict(name="timing/" + name, value=d) for name, d in seconds.items()],
            outcome=dict(status="graded" if seconds else "unavailable"),
        )

    rows = [
        row("a", dict(grading=4.7, setup=0.3, attempt=11), 12),
        row("b", dict(attempt=5, setup=2), 10),
        row("a", {}, 7),
        row("b", dict(attempt=2), 15),
        row("unmatched", {}, 19),
    ]
    r = load(rows, {"a": "goedel", "b": "calibforge"})
    assert r["missing_durations"] == {"goedel": 1}
    assert r["estimated_overlap"]["combined"]["peak"] == 2
    assert r["estimated_overlap"]["combined"]["seconds"] == 12
    assert r["estimated_overlap"]["calibforge"]["peak"] == 1
    assert r["archived_statuses"]["unmatched"] == {"unavailable": 1}
