# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import replace

import pytest

from experiments.post_training.instructions233 import live, shell_practice


@pytest.mark.parametrize("make", [shell_practice.program, shell_practice.readings])
def test_executed_history_and_wrong_followup(make):
    allowed = make(2, True)
    blocked = make(2, False)
    assert allowed.task.reports[0] == blocked.task.reports[0]
    assert allowed.task.reports[1] != blocked.task.reports[1]
    factory = live.ShellSimMachineFactory()
    for exercise in (allowed, blocked):
        messages = asyncio.run(shell_practice.demonstrate(factory, exercise))
        assert [m["content"] for m in messages if m["role"] == "user"] == list(exercise.task.requests)
        assert [m["content"] for m in messages if m["role"] == "assistant"].count("DONE") == 2
    with pytest.raises(ValueError, match="Invalid demonstration"):
        asyncio.run(shell_practice.demonstrate(factory, replace(blocked, followup=allowed.followup)))
