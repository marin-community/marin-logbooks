# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from shellbox.machine import ExitReason, Result
from taskcompendium.models import ConversationInput, TaskSpec, TextMessage

from rolloutengine.agents.mini_swe.agent import MiniSweModelFormat, MiniSweOptions, mini_swe_harness, run_mini_swe
from rolloutengine.agents.model_relay import VllmTokenizer
from rolloutengine.models import ModelTurn, Rollout
from rolloutengine.test_support import (
    REPLAY_MODEL,
    ReplayEndpoint,
    ReplayMachine,
    recorded_commands,
    recorded_requests,
    replay_rollout,
    replay_scenarios,
    without_stream,
)

REPLAY = replay_scenarios(Path(__file__).parent / "fixtures" / "mini_swe" / "harbor_replay.json")
WRAPPER = ("/bin/sh", "-c", 'exec /bin/sh -c "$1" 2>&1', "mini-swe-command")
UNAME_ARGV = ("/bin/sh", "-c", "uname -s && uname -r && uname -v && uname -m")


def replay_machine(recorded: dict[str, Any]) -> ReplayMachine:
    """Answer each command with the result that mini-swe-agent's command got, and the system information probe."""
    system, _node, release, version, machine = recorded["uname"]
    uname = Result(0, f"{system}\n{release}\n{version}\n{machine}\n".encode(), b"", False, False, ExitReason.EXITED)
    return ReplayMachine(recorded["machine"], WRAPPER, fixed_results={UNAME_ARGV: uname})


def sent_request(request: dict[str, Any]) -> dict[str, Any]:
    """Harbor's request as vLLM reads it.

    Harbor sends back the SDK's dump of each reply, whose unset fields are null; vLLM ignores null message fields.
    """
    body = dict(request["request"])
    body["messages"] = [
        {key: value for key, value in message.items() if value is not None} for message in body["messages"]
    ]
    return {**request, "request": body}


async def mini_swe_rollout(recorded: dict[str, Any], model: ReplayEndpoint, machine: ReplayMachine) -> Rollout:
    options = recorded["options"]

    def harness(client):
        return mini_swe_harness(
            MiniSweOptions(
                max_input_tokens=options["max_input_tokens"],
                max_output_tokens=options["max_output_tokens"],
                model_format=MiniSweModelFormat(options["model_format"]),
            ),
            VllmTokenizer(client, REPLAY_MODEL),
        )

    return await replay_rollout(harness, recorded["instruction"], model, machine)


@pytest.mark.parametrize("scenario", sorted(REPLAY))
async def test_mini_swe_sends_harbors_requests_and_commands(scenario):
    recorded = REPLAY[scenario]
    model = ReplayEndpoint(recorded["model"])
    machine = replay_machine(recorded)

    rollout = await mini_swe_rollout(recorded, model, machine)

    assert without_stream(model.requests) == [sent_request(request) for request in recorded_requests(recorded["model"])]
    assert machine.commands == recorded_commands(recorded["machine"])
    # Submitting, running out of context and a context rejection all end the episode for grading.
    assert rollout.failure is None


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ('["ls"]', "Missing 'command' argument in bash tool call."),
        ('{"command": ["ls"]}', "The 'command' argument of the bash tool call must be a string."),
    ],
)
async def test_a_bash_call_without_a_string_command_gets_the_format_error_prompt(arguments, error):
    recorded = REPLAY["format_errors"]
    exchanges = json.loads(json.dumps(recorded["model"]))
    exchanges[1]["response"]["choices"][0]["message"]["tool_calls"] = [
        {"id": "call_0_0", "type": "function", "function": {"name": "bash", "arguments": arguments}}
    ]
    model = ReplayEndpoint(exchanges)
    machine = replay_machine(recorded)

    rollout = await mini_swe_rollout(recorded, model, machine)

    # mini-swe-agent itself fails on such a call; the port tells the model, which continues to its submission.
    assert f"<error>\n{error}\n</error>" in model.requests[2]["request"]["messages"][-1]["content"]
    assert [command["command"] for command in machine.commands] == [recorded["machine"][0]["command"]]
    assert rollout.failure is None


class _FakeMachine:
    def __init__(self, outputs: list[Result]):
        self._outputs = list(outputs)
        self.commands: list[str] = []

    async def run(self, command) -> Result:
        if command.argv == UNAME_ARGV:
            return Result(0, b"Linux\n6.1\n#1\nx86_64\n", b"", False, False, ExitReason.EXITED)
        self.commands.append(command.argv[-1])
        return self._outputs.pop(0)


def _tool_turn(call_id: str, command: str) -> ModelTurn:
    return ModelTurn(
        message={
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "bash", "arguments": json.dumps({"command": command})},
                }
            ],
        },
        stop_reason="tool_calls",
        prompt_token_ids=(),
        response_token_ids=(),
        logprobs=(),
    )


def _text_turn(content: str) -> ModelTurn:
    return ModelTurn(
        message={"role": "assistant", "content": content},
        stop_reason="stop",
        prompt_token_ids=(),
        response_token_ids=(),
        logprobs=(),
    )


async def _run_direct(options: MiniSweOptions, turns: list[Any], token_counts: list[int], outputs: list[Result]):
    machine = _FakeMachine(outputs)
    prompts: list[Any] = []
    counts = list(token_counts)
    replies = list(turns)

    async def tokenize(_payload: dict[str, Any]) -> dict[str, int]:
        return {"count": counts.pop(0) if counts else 100, "max_model_len": 262_144}

    async def complete(prompt: Any) -> Any:
        prompts.append(prompt)
        return replies.pop(0)

    task = TaskSpec.model_construct(
        id="t1",
        context=ConversationInput(events=(TextMessage(role="user", content="Prove Main.lean"),)),
    )
    ctx = SimpleNamespace(task=task, machine=machine, rollout_id="r1")
    await run_mini_swe(options, tokenize, ctx, complete)  # type: ignore[arg-type]
    return prompts, machine


async def test_stops_after_three_consecutive_format_errors():
    options = MiniSweOptions(
        max_input_tokens=262_144,
        max_output_tokens=4096,
        model_format=MiniSweModelFormat.OPENAI,
        max_consecutive_format_errors=3,
    )
    prompts, machine = await _run_direct(
        options,
        turns=[_text_turn("no tool 1"), _text_turn("no tool 2"), _text_turn("no tool 3"), _text_turn("unreachable")],
        token_counts=[100, 200, 300, 400],
        outputs=[],
    )
    assert len(prompts) == 3
    assert machine.commands == []


async def test_invalid_submission_appends_error_and_continues_until_valid():
    check_cmd = "lean -j1 /work/Main.lean"
    options = MiniSweOptions(
        max_input_tokens=262_144,
        max_output_tokens=4096,
        model_format=MiniSweModelFormat.OPENAI,
        submission_check_command=check_cmd,
    )
    prompts, machine = await _run_direct(
        options,
        turns=[
            _tool_turn("c1", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
            _tool_turn("c2", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
        ],
        token_counts=[100, 200],
        outputs=[
            Result(0, b"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", b"", False, False, ExitReason.EXITED),
            Result(1, b"Main.lean:4:2: error: declaration uses 'sorry'\n", b"", False, False, ExitReason.EXITED),
            Result(0, b"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", b"", False, False, ExitReason.EXITED),
            Result(0, b"", b"", False, False, ExitReason.EXITED),
        ],
    )
    assert len(prompts) == 2
    assert machine.commands == [
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        check_cmd,
        "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
        check_cmd,
    ]
    obs = json.loads(prompts[1].messages[-1]["content"])
    assert obs["returncode"] == 1
    assert "Submission rejected" in obs["output"]
    assert "declaration uses 'sorry'" in obs["output"]


async def test_compacts_context_at_threshold_and_continues():
    options = MiniSweOptions(
        max_input_tokens=262_144,
        max_output_tokens=4096,
        model_format=MiniSweModelFormat.OPENAI,
        compaction_trigger_tokens=180_000,
        max_compactions=2,
    )
    prompts, machine = await _run_direct(
        options,
        turns=[
            _tool_turn("c1", "lean -j1 Main.lean"),
            _text_turn("Tried simp; next try omega on Main.lean."),
            _tool_turn("c2", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"),
        ],
        # query1 (1000) -> maybe_compact check (185_000 >= 180_000) -> comp_tok (185_200) -> query2 (1200)
        token_counts=[1000, 185_000, 185_200, 1200],
        outputs=[
            Result(0, b"ok\n", b"", False, False, ExitReason.EXITED),
            Result(0, b"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", b"", False, False, ExitReason.EXITED),
        ],
    )
    assert len(prompts) == 3
    # Second prompt is the compaction summary request (tools=[]); third is the compacted fresh context.
    assert prompts[1].options["tools"] == []
    assert len(prompts[2].messages) == 3
    assert "Tried simp; next try omega on Main.lean." in prompts[2].messages[2]["content"]
    assert machine.commands == ["lean -j1 Main.lean", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"]
