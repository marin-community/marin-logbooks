# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from rolloutengine.test_support import ReplayModel, engine, machine_runtime, rollout_spec, shell_call, tool_observations
from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import drafts, rehearsal, workspace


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
