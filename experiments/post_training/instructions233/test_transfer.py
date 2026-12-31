# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from pathlib import Path

import pytest

from experiments.post_training.instructions233 import collect, live, replay, screen, transfer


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
def test_followup_on_disk(tmp_path: Path, domain: transfer.Domain, accept: bool, command: str, revision: str):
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

        return await live.episode(
            live.ShellSimMachineFactory(),
            send,
            collect.MODELS["snowball"],
            case,
            screen.Prompt.NATIVE,
            live.ActionMode.LAYOUT,
        )

    result = asyncio.run(run(revision, accept))
    assert result["passed"]
    factory = live.ShellSimMachineFactory()
    case = transfer.assignment("test", domain, 0, accept)
    assert asyncio.run(replay.replay(factory, case, result)).passed
    path = tmp_path / "actions.jsonl"
    path.write_text(json.dumps(dict(endpoint="local", **result)) + "\n")
    with pytest.raises(ValueError, match="workspace protocol"):
        asyncio.run(replay.audit([case], screen.Prompt.NATIVE, live.ActionMode.NATIVE, "snowball", "local", path))
    result["trace"][3]["action"] = "RUN true"
    with pytest.raises(ValueError, match="Cannot reproduce"):
        asyncio.run(replay.replay(factory, case, result))
    stale = asyncio.run(run(command, accept))
    assert stale["stages"][0]["passed"] and not stale["passed"]
    wrong_policy = asyncio.run(run(revision, not accept))
    assert wrong_policy["stages"][0]["passed"] and not wrong_policy["passed"]


def test_transfer_depends_on_solving_both_sides_and_counts_cost_on_failures():
    passed = replay.Attempt(True, 10, 1)
    failed = replay.Attempt(False, 10, 1)
    baseline = {("dispatch", i, s): passed if s else failed for i in range(30) for s in (True, False)}
    candidate = {("dispatch", i, s): passed if not s else failed for i in range(30) for s in (True, False)}
    assert replay.comparison(baseline, candidate)["wins"] == 0
    for i in range(12):
        candidate["dispatch", i, True] = replay.Attempt(True, 30, 3)
    report = replay.comparison(baseline, candidate)
    assert report["transferred"] and report["delta"] == 0.4
    assert not report["within_token_budget"]
