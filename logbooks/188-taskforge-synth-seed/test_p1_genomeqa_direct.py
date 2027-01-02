# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise fixed-interval references through the runtime answer extractor."""

import pytest
from p1_genomeqa_direct import interval_question, verified_interval_task
from taskcompendium.grading import answer_submission, grade_result
from taskcompendium.models import ConversationTrace, GradingAttempt, TextMessage, verifyit_spec
from taskforge.stages.quality import read_choices
from verifyit.modes.grade_mcq import grade_mcq_candidate


@pytest.mark.parametrize(
    ("operation", "correct"),
    (
        ("coordinate-conversion", "[4, 13) and [7, 11)"),
        ("annotation-ordering", "X starts first, and Y ends first."),
        ("interval-comparison", "X spans 5 more bases."),
    ),
)
def test_interval_reference_and_closed_form_controls(operation, correct):
    task, controls = verified_interval_task({
        "annotated_intervals": [[5, 13], [8, 11]],
        "operation": operation,
        "mc_key_position": "C",
        "source_revision": "fixture",
        "seed_id": "example",
    }, "example")
    visible = read_choices(task)
    assert visible.valid and dict(visible.entries)["C"] == correct
    spec = verifyit_spec(task.grader)

    observed = []
    for control in controls:
        reply = TextMessage(role="assistant", content=control.candidate.reply)
        attempt = GradingAttempt(ConversationTrace(events=(*task.context.events, reply)))
        submission = answer_submission(task, attempt)
        result = grade_result(spec, grade_mcq_candidate(spec, submission.value))
        observed.append(result.reward)

    assert observed == [1.0, 0.0, 0.0]


def test_tied_and_unrecorded_comparisons_are_skipped():
    assert interval_question("annotation-ordering", [[5, 13], [5, 11]]) is None
    assert interval_question("interval-comparison", [[5, 13], [20, 28]]) is None
    assert interval_question("strand-interpretation", [[5, 13], [20, 28]]) is None
