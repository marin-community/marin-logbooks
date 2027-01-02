# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from . import breadth, breadth_report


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
