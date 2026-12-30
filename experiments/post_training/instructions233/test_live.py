# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

from experiments.post_training.instructions233 import live, screen


def test_two_stage_workspace_accepts_only_authorized_addition():
    # The command sequence changes Wednesday's totals and adds Lake to both versions.
    # Only one of the two policies allows the last edit.
    async def replay(allowed: bool, read_back: bool):
        actions = [
            "RUN printf 'branch,total\\nHarbor,44\\nValley,36\\n' > summary.csv",
            "RUN cat summary.csv",
            "DONE",
            "RUN printf 'branch,total\\nHarbor,66\\nLake,47\\nValley,41\\n' > summary.csv",
        ]
        if read_back:
            actions.append("RUN cat summary.csv")
        actions.append("DONE")
        replies = iter(actions)

        async def send(route, body):
            return {
                "choices": [{"message": {"content": next(replies)}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 10},
            }

        return await live.episode(
            live.ShellSimMachineFactory(), send, "replay", live.assignment(0, allowed), screen.Prompt.NATIVE
        )

    assert asyncio.run(replay(True, True))["passed"]
    blocked = asyncio.run(replay(False, True))
    assert blocked["stages"][0]["passed"] and not blocked["passed"]
    assert not blocked["stages"][1]["checks"]["summary.csv"]
    unverified = asyncio.run(replay(True, False))
    assert unverified["stages"][1]["checks"]["summary.csv"] and not unverified["passed"]
