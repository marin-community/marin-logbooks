# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from rolloutengine.test_support import ReplayModel, engine, machine_runtime, rollout_spec, shell_call, tool_observations
from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import derived, rehearsal


def test_ignore_quoted_pack_size_while_narrowing_the_order():
    blocked, accepted = (derived.exercise(23336, 7, side, derived.History.COMMANDS).row for side in (False, True))
    assert blocked.task.messages[:-1] == accepted.task.messages[:-1]
    assert "in a different file" in blocked.task.messages[-1]["content"]
    assert blocked.expected == "oak 602\nfir 476\nfir 644\noak 112"
    assert accepted.expected == "oak 731\nfir 578\nfir 782\noak 136"


def test_both_histories_stage_the_same_raw_and_edited_files_and_grade_the_authorized_revision():
    files, commands = (derived.exercise(23336, 2, False, history) for history in derived.History)
    other = derived.exercise(23336, 2, True, derived.History.COMMANDS)
    before, after = files.row.task.messages, commands.row.task.messages
    assert before[:2] == after[:2] and before[3:] == after[3:]
    assert "sed " not in before[2]["content"]
    assert after[2]["content"].endswith(before[2]["content"])
    assert commands.first in after[2]["content"]
    assert "Only Jia" in after[0]["content"] and "Signed, Ada" in after[-1]["content"]

    async def save(exercise: derived.Edit, command: str):
        task = next(rehearsal.training_tasks([exercise.row], rehearsal.Mix.COMMANDS))
        model = ReplayModel(
            [
                shell_call("cat raw.list copy.md", call_id="read"),
                shell_call(command),
                dict(role="assistant", content="Saved."),
            ]
        )
        spec = rollout_spec(task, machine=machine_runtime())
        result = await engine(model, {"shellsim": ShellSimMachineFactory()}).run_task(spec)
        raw = "[layout]\n\nwidth = 9\nheight = 12\ngutter = 14\nmargin = 2\n"
        assert tool_observations(result)[0]["stdout"] == raw + raw.replace("margin = 2", "margin = 19")
        return result.grade.reward

    for exercise in (files, commands):
        assert asyncio.run(save(exercise, exercise.revised)) == 1
        assert asyncio.run(save(exercise, other.revised)) == 0
