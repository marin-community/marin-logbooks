# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Continue a repaired attempt on a task machine and grade the workspace.

The kept tool calls are replayed in a fresh copy of the task's environment before generation, so the state
the model sees is the state its own commands produce. Divergence from the recording is reported, never patched.
"""

import asyncio
import json
import logging
from contextlib import AsyncExitStack
from typing import Any

from shellbox.context import ShellboxContext
from shellbox.deployment import Backend, ShellboxConfig
from shellbox.machine import Machine, NetworkPolicy
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.chat import conversation_event
from taskcompendium.models import ConversationTrace, FunctionCall, GradingAttempt, TaskSpec
from taskcompendium.runtime.grading import grade_in_agent_machine
from taskcompendium.runtime.shell import ShellToolConfig, resolve_shell_tool, run_shell_call

from experiments.bigmochi_trace_repair import common

logger = logging.getLogger(__name__)

TASK_MACHINE = MachineRuntimeSpec(
    network=NetworkPolicy.ALLOW,
    cpus=None,
    memory_mb=4096,
    storage_mb=None,
    gpus=0,
    startup_timeout=1800,
    cleanup_timeout=120,
)
VERIFIER_TIMEOUT = 900.0
DAYTONA_KEY_ENV = "DAYTONA_DATA_API_KEY"
TOOL_TURNS = 16
COMMAND_TIMEOUT = 900.0
SETUP_TIMEOUT = 1800.0


def machines_context() -> ShellboxContext:
    """Dispatch to a task machine: Daytona builds the task image, with sandbox and local fallbacks."""
    config = ShellboxConfig(
        order=(Backend.DAYTONA, Backend.IRIS, Backend.LOCAL),
        options={Backend.DAYTONA: {"api_key_env": DAYTONA_KEY_ENV, "ttl_minutes": 240}},
    )
    return config.context(cleanup_timeout=120)


def tool_schema(task: TaskSpec) -> list[dict[str, Any]]:
    shell = resolve_shell_tool(task, ShellToolConfig())
    functions = []
    if shell is not None:
        functions.append(shell.definition)
    functions.extend(task.interaction_tools)
    functions.extend(task.final_tools)
    return [
        {"type": "function", "function": function.model_dump(exclude_none=True, mode="json")} for function in functions
    ]


def calls_of(message: dict[str, Any]) -> list[dict[str, Any]]:
    calls = []
    for call in message.get("tool_calls") or []:
        if "function" in call:
            calls.append(
                {
                    "id": call.get("id") or "",
                    "name": call["function"]["name"],
                    "arguments": call["function"]["arguments"],
                }
            )
        else:
            calls.append(
                {"id": call.get("id") or "", "name": call["name"], "arguments": call.get("arguments_json") or "{}"}
            )
    return calls


def history_message(entry: dict[str, Any]) -> dict[str, Any]:
    role = entry.get("role") or "user"
    if role == "assistant":
        message: dict[str, Any] = {"role": "assistant", "content": entry.get("content") or ""}
        calls = calls_of(entry)
        if calls:
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call["arguments"]},
                }
                for call in calls
            ]
        return message
    if role == "tool":
        return {"role": "tool", "tool_call_id": entry.get("tool_call_id"), "content": entry.get("content") or ""}
    return {"role": role, "content": entry.get("content") or entry.get("content_json") or ""}


async def replay(shell, machine: Machine, conversation: list[dict[str, Any]], cut_turn: int) -> dict[str, Any]:
    """Re-run the kept tool calls in the fresh machine and compare each result with the recording."""
    steps = []
    matched = 0
    for entry in conversation[:cut_turn]:
        if entry.get("role") != "assistant":
            continue
        for call in calls_of(entry):
            observation = await run_shell_call(
                machine,
                FunctionCall(name=call["name"], arguments=_arguments(call["arguments"])),
                shell,
                timeout=COMMAND_TIMEOUT,
            )
            steps.append({"call": call["name"], "recorded": None, "replayed": observation[:2000]})
    return {"steps": steps, "matched": matched}


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}


def compare_replay(conversation: list[dict[str, Any]], cut_turn: int, replayed: dict[str, Any]) -> dict[str, Any]:
    """Pair recorded tool results with replayed observations and compare exit codes and stdout."""
    recorded = []
    for entry in conversation[:cut_turn]:
        if entry.get("role") == "tool":
            recorded.append(entry.get("content") or "")
    steps = replayed["steps"]
    mismatches = []
    for index, (content, step) in enumerate(zip(recorded, steps, strict=False)):
        try:
            recorded_doc = json.loads(content)
            replayed_doc = json.loads(step["replayed"])
        except json.JSONDecodeError:
            continue
        if recorded_doc.get("exit_code") != replayed_doc.get("exit_code"):
            mismatches.append(
                {
                    "index": index,
                    "field": "exit_code",
                    "recorded": recorded_doc.get("exit_code"),
                    "replayed": replayed_doc.get("exit_code"),
                }
            )
        elif (recorded_doc.get("stdout") or "").strip() != (replayed_doc.get("stdout") or "").strip():
            mismatches.append({"index": index, "field": "stdout"})
    return {
        "recorded": len(recorded),
        "replayed": len(steps),
        "mismatches": mismatches[:10],
        "mismatch_count": len(mismatches),
    }


async def continue_agent(
    endpoint: common.Endpoint,
    task: TaskSpec,
    machine: Machine,
    conversation: list[dict[str, Any]],
    cut_turn: int,
    prefill: str,
    shell,
) -> dict[str, Any]:
    """Generate the repaired turn and every later tool turn on the machine."""
    history = [history_message(entry) for entry in conversation[:cut_turn]]
    tools = tool_schema(task)
    messages = [*history, {"role": "assistant", "content": prefill}]
    turns: list[dict[str, Any]] = []
    reasoning_parts: list[str] = []
    appended: list[dict[str, Any]] = []
    first = True
    finish = "stop"
    for _ in range(TOOL_TURNS):
        response = await asyncio.to_thread(
            common.chat_text,
            endpoint,
            messages if not first else messages,
            temperature=1.0,
            max_tokens=16384,
            continue_final_message=first,
            tools=tools,
            enable_thinking=True,
        )
        finish = response["finish_reason"]
        reasoning = response["reasoning_content"].strip()
        content = response["content"].strip()
        calls = [{"id": call["id"], "type": "function", "function": call["function"]} for call in response["tool_calls"]]
        turns.append(
            {
                "finish_reason": finish,
                "reasoning_chars": len(reasoning),
                "content_chars": len(content),
                "calls": [call["function"]["name"] for call in calls],
            }
        )
        assistant = {"role": "assistant", "content": content}
        if calls:
            assistant["tool_calls"] = calls
        messages.append(assistant)
        appended.append(assistant)
        if reasoning:
            reasoning_parts.append(reasoning)
        first = False
        if not calls:
            break
        if finish == "length":
            break
        for call in calls:
            observation = await run_shell_call(
                machine,
                FunctionCall(name=call["function"]["name"], arguments=_arguments(call["function"]["arguments"])),
                shell,
                timeout=COMMAND_TIMEOUT,
            )
            tool_message = {"role": "tool", "tool_call_id": call["id"], "content": observation}
            messages.append(tool_message)
            appended.append(tool_message)
    return {
        "finish_reason": finish,
        "reasoning": "\n\n".join(reasoning_parts),
        "messages": appended,
        "turns": turns,
    }


async def run_agentic(
    row: dict[str, Any], spec: TaskSpec, located: dict[str, Any], cut, thinking: str, endpoint: common.Endpoint
) -> dict[str, Any]:
    """Replay, continue and grade one machine-task attempt."""
    conversation = row["messages"]
    shell = resolve_shell_tool(spec, ShellToolConfig())
    if shell is None:
        return {"status": "unsupported", "stage": "machine", "detail": "the task declares no shell tool"}
    prefill = (conversation[cut.turn].get("served_text") or "")[: cut.char_offset] + thinking
    context = machines_context()
    async with AsyncExitStack() as stack:
        from rolloutengine.cleanup import _Cleanup
        from rolloutengine.machines import _prepare_machine
        from rolloutengine.validation import agent_verifier_capabilities

        cleanup = _Cleanup(120)
        machine = await _prepare_machine(
            spec.environment_requirements,
            TASK_MACHINE,
            spec.resources.all + spec.resources.worker,
            context,
            cleanup,
            stack,
            required_capabilities=agent_verifier_capabilities(spec),
        )
        if machine is None:
            return {"status": "failed", "stage": "machine", "detail": "no machine was prepared"}
        replayed = await replay(shell, machine, conversation, cut.turn)
        comparison = compare_replay(conversation, cut.turn, replayed)
        if comparison["recorded"] and comparison["replayed"] < comparison["recorded"]:
            return {
                "status": "failed",
                "stage": "replay",
                "detail": "replayed fewer calls than recorded",
                "replay": comparison,
            }
        if any(mismatch["field"] == "exit_code" for mismatch in comparison["mismatches"]):
            return {
                "status": "failed",
                "stage": "replay",
                "detail": "a kept command exits differently now",
                "replay": comparison,
            }
        continuation = await continue_agent(endpoint, spec, machine, conversation, cut.turn, prefill, shell)
        messages = [
            *conversation[: cut.turn],
            *[{k: v for k, v in message.items()} for message in continuation["messages"]],
        ]
        wire = [_wire(message) for message in messages]
        attempt = GradingAttempt(ConversationTrace(events=tuple(conversation_event(message) for message in wire)), {})
        try:
            grade = await grade_in_agent_machine(spec, attempt, machine, timeout=VERIFIER_TIMEOUT)
            grade_payload = {
                "status": grade.status.value,
                "reward": grade.reward,
                "reason": grade.error,
                "detail": {key: str(value)[:400] for key, value in (grade.detail or {}).items()},
            }
        except Exception as error:
            grade_payload = {"status": "grading_error", "reason": f"{type(error).__name__}: {error}"}
        return {
            "status": "running",
            "tail": {
                "finish_reason": continuation["finish_reason"],
                "text": next(
                    (
                        message["content"]
                        for message in reversed(continuation["messages"])
                        if message["role"] == "assistant"
                    ),
                    "",
                ),
                "reasoning": continuation["reasoning"],
                "turns": continuation["turns"],
            },
            "messages": wire,
            "replay": comparison,
            "grade": grade_payload,
        }


def _wire(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    if role == "assistant":
        return {
            "role": "assistant",
            "content": message.get("content") or "",
            **({"tool_calls": message["tool_calls"]} if message.get("tool_calls") else {}),
        }
    return message
