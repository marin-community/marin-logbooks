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
