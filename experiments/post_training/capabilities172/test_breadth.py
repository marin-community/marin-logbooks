# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from . import breadth, breadth_format, breadth_report, practice_report
from .release_meter import count_output


def test_numeric_labels_are_mapped_in_display_order():
    row = {
        "question": "Which?",
        "choices": {"text": ["one", "two", "three", "four"], "label": ["2", "4", "3", "1"]},
        "answerKey": "4",
    }
    question, target = breadth.question_target("science", row)
    assert "B. two" in question
    record = {"subject": "science", "target": target}
    assert breadth_report.grade(record, 0, "b.")
    assert not breadth_report.grade(record, 0, "A or B")
    assert not breadth_report.grade(record, 0, "4")


def test_paired_draws_are_resampled_as_one_question_within_subject():
    # Every first-subject question breaks even across draws. The other subject always wins.
    deltas = np.array([[[1, -1], [1, 1]], [[-1, 1], [1, 1]]])
    assert breadth_report.accuracy_interval(deltas) == [0.5, 0.5]


def test_continuation_pairs_the_same_questions_without_reusing_interrupted_window():
    indices = breadth_report.matched_indices(breadth_report.Window.REPLICATION)
    assert len(indices) == 1792
    assert indices[:896] == list(range(128, 1024))
    assert indices[896:] == [i + 1024 for i in indices[:896]]
    row = {"subject": "intermediate", "question": "Find x."}
    assert breadth_report.tail_options(row, 0) == breadth.options(row, 1152)
    assert breadth_report.tail_options(row, 895) == breadth.options(row, 2047)


def test_terminal_choice_box_is_diagnostic_only():
    score = breadth_format.classify("science", "B", r"\boxed{B}.")
    assert score.recovered and not score.strict
    assert not breadth_format.classify("science", "B", r"\boxed{A} or \boxed{B}").recovered
    assert not breadth_format.classify("science", "B", r"\boxed{B} or A").recovered
    assert not breadth_format.classify("wino", "A", r"\boxed{D}").terminal_box


def test_hindsight_uses_cheapest_extra_success_and_charges_failures():
    def result(length, correct):
        return practice_report.Result(correct, False, 10, count_output([1] * length, "stop"))

    release = [result(30, True)] * 3 + [result(30, False)] * 3
    first = [result(2, False), result(3, True), result(5, False)]
    second = [result(11, True), result(7, False), result(8, True)]
    bound = breadth_report.two_draw_bound(release, first + second)
    assert bound["target"] == 2 and bound["budget"] == 30
    assert bound["minimum_at_target"] == 13
    second[0] = second[2] = result(4, False)
    assert breadth_report.two_draw_bound(release, first + second)["minimum_at_target"] is None
