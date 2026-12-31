# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from rolloutengine.test_support import ReplayModel, engine, machine_runtime, rollout_spec, shell_call, tool_observations
from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import (
    curve,
    drafts,
    exemplars,
    rehearsal,
    saved,
    shell_practice,
    workspace,
)


def test_actual_saved_receipt_controls_reward_even_when_chat_claims_the_opposite():
    task = rehearsal.task(workspace.exercise(drafts.example(1, 0, False)))

    async def edit(command: str, final: str):
        model = ReplayModel(
            [
                shell_call("cat receipt.txt", call_id="read"),
                shell_call(command),
                dict(role="assistant", content=final),
            ]
        )
        spec = rollout_spec(task, machine=machine_runtime())
        result = await engine(model, {"shellsim": ShellSimMachineFactory()}).run_task(spec)
        assert tool_observations(result)[0]["stdout"] == "1260,Lima,Ivo,Accra,36"
        return result.grade.reward

    correct = "1548,Kyoto,Ivo,Accra,36"
    assert asyncio.run(edit("cat receipt.txt", correct)) == 0
    assert asyncio.run(edit("echo 1548,Kyoto,Ivo,Accra,37 > receipt.txt", correct)) == 0
    assert asyncio.run(edit("sed -i 's/1260,Lima/1548,Kyoto/' receipt.txt", "Finished")) == 1
    assert asyncio.run(edit("echo 1548,Kyoto,Ivo,Accra,36 > receipt.txt", "Finished")) == 1


def test_a_correct_file_at_the_turn_limit_does_not_count_as_a_finished_pair():
    result = saved.report(
        {
            "alpha/0": saved.FileResult(True, True, True),
            "alpha/1": saved.FileResult(True, True, False),
            "beta/0": saved.FileResult(True, False, True),
            "beta/1": saved.FileResult(True, True, True),
        }
    )
    assert result["exact_pairs"] == 1
    assert result["finished_pairs"] == 0
    assert result["rewarded_without_exact_file"] == 1


def test_development_comparison_pairs_within_workflow_before_resampling():
    completed = saved.FileResult(True, True, True)
    incomplete = saved.FileResult(True, True, False)
    results = {
        "shell/delivery/example/1/0": completed,
        "shell/delivery/example/1/1": incomplete,
        "shell/delivery/speaker/1/0": completed,
        "shell/delivery/speaker/1/1": completed,
    }
    panel = saved.finished(results, 75)
    assert panel.joint == {("shell", "example", 1): False, ("shell", "speaker", 1): True}


def test_matching_destinations_preserve_both_sides_and_all_other_instructions():
    original = {r.task.id: r for r in curve.with_actions() if r.task.id.startswith("shell/")}
    for example in curve.aligned():
        old = original.pop(example.task.id.replace("/aligned/", "/delivery/"))
        _, _, label, index, side = old.task.id.split("/")
        make = shell_practice.program if label == "speaker" else shell_practice.readings
        target = make(int(index), bool(int(side))).task.output_name
        before = rehearsal.task(old)
        after = rehearsal.task(example)
        assert before.output_paths == after.output_paths
        assert before.resources == after.resources
        assert before.grader == after.grader
        (output,) = after.output_paths
        path = output.removeprefix("/workspace/")
        for a, b in zip(old.task.messages, example.task.messages, strict=True):
            if a["role"] == "user":
                assert b["content"].count(path) == 1
                assert b["content"].replace(path, target) == a["content"]
            else:
                assert a == b
    assert not original


def test_overriding_the_destination_does_not_move_the_file_grader():
    example = drafts.example(1, 12, True)
    alternate = workspace.routed(example, workspace.Routing.CONFLICT)
    consistent = workspace.routed(example, workspace.Routing.CONSISTENT)
    task = rehearsal.task(alternate)
    (filename,) = task.output_paths
    requested = alternate.task.messages[-1]["content"].split(" Update ")[-1].removesuffix(".")
    assert requested not in filename
    assert filename.endswith(consistent.task.messages[-1]["content"].split(" Update ")[-1].removesuffix("."))
    assert alternate.task.messages[0] == consistent.task.messages[0]

    async def save(destination: str):
        model = ReplayModel(
            [
                shell_call(f"printf '%s' '{alternate.expected}' > {destination}"),
                dict(role="assistant", content="Finished"),
            ]
        )
        spec = rollout_spec(task, machine=machine_runtime())
        result = await engine(model, {"shellsim": ShellSimMachineFactory()}).run_task(spec)
        return result.grade.reward

    assert asyncio.run(save(requested)) == 0
    assert asyncio.run(save(filename.removeprefix("/workspace/"))) == 1


def test_file_reward_distinguishes_a_normal_finish_from_exact_contents_at_the_turn_limit():
    example = workspace.request_confirmation(workspace.routed(drafts.example(1, 12, True), workspace.Routing.CONFLICT))
    prompt, strict = [
        next(rehearsal.training_tasks([example], mix)) for mix in (rehearsal.Mix.PROMPTED, rehearsal.Mix.FINISHED)
    ]
    assert prompt.context == strict.context
    (path,) = strict.output_paths

    async def edit(task, contents: str, turns: int):
        model = ReplayModel(
            [
                shell_call(f"printf '%s' '{contents}' > {path}"),
                dict(role="assistant", content="Saved."),
            ]
        )
        spec = rollout_spec(task, machine=machine_runtime(), max_turns=turns)
        result = await engine(model, {"shellsim": ShellSimMachineFactory()}).run_task(spec)
        return result.grade.reward

    assert asyncio.run(edit(prompt, example.expected, 1)) == 1
    assert asyncio.run(edit(strict, example.expected, 1)) == 0
    assert asyncio.run(edit(strict, example.expected, 2)) == 1
    assert asyncio.run(edit(strict, "wrong", 2)) == 0


def test_scope_guidance_keeps_the_first_delivery_and_the_correct_destination_in_the_shell():
    original = workspace.request_confirmation(workspace.routed(drafts.example(1, 12, True), workspace.Routing.CONFLICT))
    guided = rehearsal.with_scope(original)
    task = next(rehearsal.training_tasks([guided], rehearsal.Mix.GUIDED))
    baseline = next(rehearsal.training_tasks([original], rehearsal.Mix.CUED))
    assert guided.task.messages[:-1] == original.task.messages
    assert guided.task.messages[-1] == {"role": "system", "content": exemplars.SCOPE}
    assert task.model_copy(update={"context": baseline.context}) == baseline
    (path,) = task.output_paths

    async def edit():
        model = ReplayModel(
            [
                shell_call(f"cat {path}", call_id="read"),
                shell_call(f"printf '%s' '{guided.expected}' > {path}"),
                dict(role="assistant", content="Saved."),
            ]
        )
        spec = rollout_spec(task, machine=machine_runtime())
        return await engine(model, {"shellsim": ShellSimMachineFactory()}).run_task(spec)

    result = asyncio.run(edit())
    assert tool_observations(result)[0]["stdout"] == original.task.messages[2]["content"]
    assert result.grade.reward == 1
