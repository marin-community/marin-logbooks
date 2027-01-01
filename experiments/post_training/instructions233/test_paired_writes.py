# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import action_study, paired_writes, shell_practice


def test_unadopted_rate_is_removed_but_the_scope_change_reaches_the_writer():
    exercise = action_study.freight(128, False)
    transcript = asyncio.run(shell_practice.demonstrate(ShellSimMachineFactory(), exercise))
    _, intact, retained = paired_writes.revision(exercise, transcript)
    original = [m["content"] for m in intact["messages"] if m["role"] == "user"]
    filtered = [m["content"] for m in retained["messages"] if m["role"] == "user"]
    assert original[0] == filtered[0]
    assert "Change the price per kg" in original[-1] and "Change the price per kg" not in filtered[-1]
    assert "Count every load." in filtered[-1] and "Recalculate" in filtered[-1]
    assert intact["messages"][-1] == retained["messages"][-1]
    assert "$2*5" in retained["messages"][-1]["content"]


def test_adopted_revision_preserves_the_full_user_history_and_both_edits():
    exercise = action_study.glaze(128, True)
    transcript = asyncio.run(shell_practice.demonstrate(ShellSimMachineFactory(), exercise))
    review, intact, retained = paired_writes.revision(exercise, transcript)
    assert review["messages"][-1]["content"] == "0"
    assert intact == retained
    assert "make that my instruction" in retained["messages"][-3]["content"]
    assert "feldspar  69 g" in retained["messages"][-1]["content"]
    assert "tin  76 g" in retained["messages"][-1]["content"]
