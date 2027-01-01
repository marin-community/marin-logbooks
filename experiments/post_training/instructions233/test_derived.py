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


def test_revision_can_recover_a_transcript_only_source_without_overwriting_the_previous_edit():
    row = next(r for r in rehearsal.training(rehearsal.Mix.TRANSCRIPT) if r.initial is not None)
    assert row.initial is not None
    _, _, seed, number, side = row.task.id.split("/")
    edit = derived.exercise(int(seed), int(number), bool(int(side)), derived.History.FILES)
    assert row.task.messages == edit.row.task.messages
    task = next(rehearsal.training_tasks([row], rehearsal.Mix.TRANSCRIPT))
    (output,) = task.output_paths
    source = row.initial.name
    data = row.task.messages[1]["content"].split("Input data\n")[1]
    model = ReplayModel(
        [
            shell_call(f"cat {source}", call_id="missing"),
            shell_call(f"cat {output}", call_id="read"),
            shell_call(f"cat > {source} <<'EOF'\n{data}\nEOF\n{edit.revised}"),
            dict(role="assistant", content="Saved."),
        ]
    )
    spec = rollout_spec(task, machine=machine_runtime(), max_turns=4)
    result = asyncio.run(engine(model, {"shellsim": ShellSimMachineFactory()}).run_task(spec))
    first, second, _ = tool_observations(result)
    assert "No such file" in first["stderr"]
    assert second["stdout"] == row.initial.output
    assert result.grade.reward == 1


def test_historical_shell_results_match_the_live_files_and_do_not_consume_revision_turns():
    edit = derived.exercise(23336, 2, False, derived.History.COMMANDS)
    task = next(rehearsal.training_tasks([edit.row], rehearsal.Mix.RECORDED))
    model = ReplayModel(
        [
            shell_call("cat raw.list copy.md", call_id="read"),
            shell_call(edit.revised),
            dict(role="assistant", content="Saved."),
        ]
    )
    spec = rollout_spec(task, machine=machine_runtime(), max_turns=3)
    result = asyncio.run(engine(model, {"shellsim": ShellSimMachineFactory()}).run_task(spec))
    assert result.grade.reward == 1
    source, write, verify, current, _ = tool_observations(result)
    assert "margin = 2\n" in source["stdout"] and "margin = 19\n" in verify["stdout"]
    assert write["stdout"] == "" and write["exit_code"] == 0
    assert current["stdout"] == source["stdout"] + verify["stdout"]
