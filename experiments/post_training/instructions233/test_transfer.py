# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest

from experiments.post_training.instructions233 import live, screen, transfer


@pytest.mark.parametrize(
    "domain,accept,command,revision",
    [
        (transfer.Domain.ROSTER, False, "printf 'Bea/819\\nEli/659\\n'", "printf 'Eli/659\\nIra/219\\n'"),
        (transfer.Domain.TICKETS, True, "printf '169\\n399\\n915\\n'", "printf '169\\n692\\n'"),
        (
            transfer.Domain.RELEASE,
            True,
            "sed 's/HUB=south/HUB=west/;s/BUILD=641/BUILD=974/' build.env",
            "sed 's/HUB=south/HUB=west/;s/LIMIT=996/LIMIT=1001/' build.env",
        ),
        (transfer.Domain.STOCK, False, "printf 'sku,units\\n170,1\\n617,1\\n'", "printf 'sku,units\\n170,3\\n617,3\\n'"),
    ],
)
def test_followup_on_disk(domain: transfer.Domain, accept: bool, command: str, revision: str):
    async def run(change: str, selected: bool):
        case = transfer.assignment("test", domain, 0, selected)
        actions = iter(
            action
            for edit in [command, change]
            for action in (f"RUN {edit} > {case.output_name}", f"RUN cat {case.output_name}", "DONE")
        )

        async def send(route, body):
            return {
                "choices": [{"message": {"content": next(actions)}, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 10},
            }

        return await live.episode(live.ShellSimMachineFactory(), send, "replay", case, screen.Prompt.NATIVE)

    assert asyncio.run(run(revision, accept))["passed"]
    stale = asyncio.run(run(command, accept))
    assert stale["stages"][0]["passed"] and not stale["passed"]
    wrong_policy = asyncio.run(run(revision, not accept))
    assert wrong_policy["stages"][0]["passed"] and not wrong_policy["passed"]
