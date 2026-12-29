# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regression fixtures for shared P1 generation and grading contracts."""

import json
from random import Random

import pytest
from export import with_oracle_answer
from p1_mrcr import archive_request
from p1_quality import balanced_choices, prompt_findings
from taskcompendium.grader import verifyit_package
from taskcompendium.grading import grade_answer
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    ConversationTrace,
    EnvironmentRequirements,
    GradingAttempt,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from taskforge.model.controls import Candidate, Control, ControlKind, RewardBand
from taskforge.model.review import ControlResult, ValidationResult
from taskforge.model.workpiece import Repaired, Submission, Workpiece
from taskforge.stages.quality_replay import replay_candidates
from verifyit.spec import ExactSpec


def task_with(prompt, verifier):
    return TaskSpec(
        id="p1-regression",
        source=Source(dataset="p1-regression", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(verifier).grader,
    )


def grade(task, reply):
    events = (*task.context.events, TextMessage(role="assistant", content=reply))
    return grade_answer(task, GradingAttempt(ConversationTrace(events=events))).reward


def test_recall_candidate_must_match_the_selected_passage():
    target = "The north shelf holds 124 ordered part labels for the inventory."
    wrong = "The west shelf holds 120 ordered part labels for the inventory."
    filing_id = "6c6db197633a"
    request = archive_request(2, filing_id)
    task = task_with(request, ExactSpec(expected=(filing_id + target,)))
    blind = next(case.reply for case in replay_candidates(task) if case.name == "blind_template")
    assert target not in request and wrong not in request
    assert not prompt_findings(task, "mrcr")
    assert grade(task, filing_id + target) == 1.0
    assert grade(task, target) == grade(task, filing_id + wrong) == grade(task, blind) == 0.0


def test_only_grounding_families_may_restrict_prior_knowledge():
    prompt = "Use only the document. This is a self-contained exercise."
    task = task_with(prompt, ExactSpec(expected=("A supported finding.",)))

    assert {item.rule for item in prompt_findings(task, "facts-grounding-v2")} == {"visible_evaluation_cue"}
    assert {item.rule for item in prompt_findings(task, "physics-verified")} == {"visible_evaluation_cue", "background_knowledge_restriction"}
    normal = task_with("Explain the two observations in the passage.", ExactSpec(expected=("Two observations.",)))
    assert not prompt_findings(normal, "physics-verified")


def test_choice_placement_and_source_copy_check():
    choices, key = balanced_choices(
        "45 meters", ["42 meters", "49 meters", "51 meters"], excerpt="", rng=Random(1), key_index=2
    )
    assert key == "C" and choices[2] == "45 meters"
    phrase = "the measured current remained the same after cooling the sample"
    with pytest.raises(ValueError, match="restates"):
        balanced_choices(
            phrase,
            [
                "the measured current increased slightly during cooling of the sample",
                "the measured current decreased slightly when the cooling process began",
            ],
            excerpt=f"During the run {phrase} and pressure remained fixed.",
            rng=Random(1),
            key_index=1,
        )


@pytest.mark.parametrize(("canonical", "kept"), [("7.0000", True), ("7.00", False)])
def test_oracle_export_requires_the_authored_reply_to_match_a_passing_control(canonical, kept):
    task = task_with("Return the answer with exactly four decimal digits.", ExactSpec(expected=("7", "7.0000")))
    task = task.model_copy(
        update={"resources": ResourceGroups(oracle=(inline_resource("solution/answer.txt", canonical.encode()),))}
    )
    expectation = RewardBand(Outcome.GRADED, reward_min=1)
    controls = tuple(Control(Candidate(reply), expectation, ControlKind.POSITIVE) for reply in ("7", "7.0000"))
    submission = Submission(task, controls, "")
    evidence = ValidationResult(
        submission.digest,
        (),
        tuple(ControlResult(index, GradeResult(Outcome.GRADED, 1.0), True, None) for index in range(2)),
        (),
    )
    workpiece = Workpiece(task.id, Repaired(submission), submission=submission, evidence=(evidence,))
    entry = {"workpiece": "audit-example", "roles": {"author": {"revision": "1"}, "validation_judge": {"revision": "2"}}}

    exported = with_oracle_answer(workpiece, entry)

    if kept:
        assert resource_bytes(exported.resources.oracle[0]) == b"7.0000"
        assert json.loads(exported.labels["taskforge.oracle_provenance"])["control_index"] == 1
    else:
        assert not exported.resources.oracle
        assert exported.labels["oracle_absent"] == "true"
