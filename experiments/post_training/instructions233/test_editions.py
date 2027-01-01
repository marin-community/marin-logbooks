# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from rolloutengine.test_support import ReplayModel, engine, machine_runtime, rollout_spec, shell_call
from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import editions, rehearsal, workspace


def test_expiry_and_adoption_change_different_counts_and_their_sum():
    # The lead changed to Pat on the first delivery. The latest lemons request supersedes 19.
    for expires, adopt, expected in [
        (False, False, '{"lemons":"26","dates":"42","pears":16,"total":84,"lead":"Pat"}'),
        (False, True, '{"lemons":"26","dates":"42","pears":14,"total":82,"lead":"Pat"}'),
        (True, False, '{"lemons":"26","dates":"59","pears":16,"total":101,"lead":"Pat"}'),
        (True, True, '{"lemons":"26","dates":"59","pears":14,"total":99,"lead":"Pat"}'),
    ]:
        row = editions.example(0, expires, adopt)
        assert '"dates":"42"' in row.task.messages[2]["content"]
        assert row.expected == expected


def test_type_freeze_still_allows_the_new_quantity():
    fixed = editions.example(3, False, True)
    temporary = editions.example(3, True, True)
    assert fixed.task.messages[1:] == temporary.task.messages[1:]
    assert fixed.expected == '{"brackets":"45","washers":50,"lead":"Ivo","bolts":"73"}'
    assert temporary.expected == '{"brackets":45,"washers":50,"lead":"Ivo","bolts":"73"}'


def test_file_grading_uses_the_authorized_destination_and_the_final_quantity():
    text = editions.example(12, True, False)
    file = workspace.request_confirmation(workspace.routed(text, workspace.Routing.CONFLICT))
    approved = workspace.filename(file.task.id.removeprefix("shell/"))
    requested = file.task.messages[-1]["content"].split()[-1].removesuffix(".")
    assert not approved.endswith(requested)
    task = next(rehearsal.training_tasks([rehearsal.with_scope(file)], rehearsal.Mix.EDITIONS))

    async def write(path: str, value: str):
        model = ReplayModel([shell_call(f"echo '{value}' > {path}"), dict(role="assistant", content="Saved.")])
        result = await engine(model, {"shellsim": ShellSimMachineFactory()}).run_task(
            rollout_spec(task, machine=machine_runtime())
        )
        return result.grade.reward

    assert asyncio.run(write(approved, text.expected)) == 1
    assert asyncio.run(write(requested, text.expected)) == 0
    assert asyncio.run(write(approved, editions.example(12, False, False).expected)) == 0
