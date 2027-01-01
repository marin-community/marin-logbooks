# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import pytest

from experiments.post_training.instructions233 import live, replay, screen, shell_tools


def command_choice(command: str) -> dict:
    function = dict(name="shell", arguments=json.dumps(dict(command=command)))
    call = dict(type="function", id="step", function=function)
    return dict(message=dict(tool_calls=[call]), finish_reason="tool_calls")


def test_text_commands_and_incomplete_calls_do_not_execute():
    assert not shell_tools.action(dict(message={}, finish_reason="stop"), "RUN cat data")
    choice = command_choice("cat data")
    choice["finish_reason"] = "length"
    assert not shell_tools.action(choice, "DONE")
    choice = command_choice("cat data")
    choice["message"]["tool_calls"] *= 2
    assert not shell_tools.action(choice, "")
    choice = command_choice("cat data")
    choice["message"]["tool_calls"][0]["function"]["arguments"] = '{"command":"cat a","command":"cat b"}'
    assert not shell_tools.action(choice, "")


@pytest.mark.parametrize("mode", live.TOOLS)
def test_function_calls_survive_workspace_replay(mode):
    async def run():
        case = live.assignment(0, True)
        commands = iter(
            [
                "printf 'branch,total\\nHarbor,44\\nValley,36\\n' > summary.csv",
                "cat summary.csv",
                None,
                "printf 'branch,total\\nHarbor,66\\nLake,47\\nValley,41\\n' > summary.csv",
                "cat summary.csv",
                None,
            ]
        )
        factory = live.ShellSimMachineFactory()

        async def send(route, body):
            if "structured_outputs" in body:
                choice = dict(message=dict(content="0"), finish_reason="stop")
            else:
                messages = body["messages"]
                assert "RUN " not in messages[0]["content"]
                if messages[-1]["role"] == "tool":
                    assert messages[-1]["tool_call_id"] == messages[-2]["tool_calls"][0]["id"]
                    assert json.loads(messages[-1]["content"])["exit"] == 0
                command = next(commands)
                if command:
                    choice = command_choice(command)
                else:
                    choice = dict(message=dict(content="DONE"), finish_reason="stop")
            return dict(choices=[choice], usage=dict(completion_tokens=10))

        row = await live.episode(factory, send, "replay", case, screen.Prompt.NATIVE, mode)
        assert row["passed"]
        assert (await replay.replay(factory, case, row)).passed
        row["trace"][0]["calls"][0]["function"]["arguments"] = json.dumps({"command": "true"})
        with pytest.raises(ValueError, match="Cannot reproduce"):
            await replay.replay(factory, case, row)

    asyncio.run(run())
