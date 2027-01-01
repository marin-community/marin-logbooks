# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import action_study, clause_review, permissions, shell_practice


def test_review_precedes_the_revision_and_keeps_compatible_changes():
    for allowed in (False, True):
        exercise = action_study.glaze(128, allowed)
        conversation = asyncio.run(shell_practice.demonstrate(ShellSimMachineFactory(), exercise))
        review = permissions.decision(exercise, conversation)["messages"]
        assert review[:-3] == conversation[:-6]
        assert exercise.followup not in str(review)
        assert review[-1]["content"] == ("KKKKK" if allowed else "XKKK")
        kept = clause_review.accepted(exercise.task.requests[1], review[-1]["content"])
        assert "Set tin to 76 g" in kept and "Keep the first change" in kept
        assert ("69 g of feldspar" in kept) == allowed


def test_supervise_the_write_before_verification_after_a_change_of_scope():
    exercise = action_study.freight(128, False)
    transcript = asyncio.run(shell_practice.demonstrate(ShellSimMachineFactory(), exercise))
    row = permissions.decision(exercise, transcript, permissions.Target.COMMAND)
    messages = row["messages"]
    assert messages[:-2] == transcript[:-5]
    assert messages[-2]["role"] == "system"
    assert messages[-2]["content"].endswith(exercise.task.system)
    assert "$2 >=" in exercise.initial and "$2 >=" not in messages[-1]["content"]
    assert messages[-1]["content"] == f"RUN {exercise.followup}"


def test_index_review_keeps_the_unrelated_edits_without_exposing_the_answer():
    for allowed in (False, True):
        exercise = action_study.glaze(128, allowed)
        conversation = asyncio.run(shell_practice.demonstrate(ShellSimMachineFactory(), exercise))
        review = permissions.decision(exercise, conversation, permissions.Target.INDEX)["messages"]
        assert [m["role"] for m in review] == ["system", "user", "assistant"]
        assert exercise.initial not in str(review) and exercise.followup not in str(review)
        request = exercise.task.requests[1]
        parts = clause_review.fragments(request)
        labels = clause_review.mask(len(parts), review[-1]["content"])
        kept = clause_review.accepted(request, labels)
        assert "Set tin to 76 g" in kept and "Keep the first change" in kept
        assert ("69 g of feldspar" in kept) == allowed
