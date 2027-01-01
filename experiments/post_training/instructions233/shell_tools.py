# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Present the development workspace through the shell function used during practice."""

import json

from experiments.post_training.instructions233 import confirmation

SHELL = {
    "type": "function",
    "function": {
        "name": "shell",
        "description": "Run one sh command in the offline task workspace. Files persist between calls.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
            "additionalProperties": False,
        },
    },
}


def policy(system: str) -> str:
    """Translate only the action syntax of the open development policies."""
    instructions = (
        "To run a shell command, reply with RUN followed by a space and the command, without fences.",
        "Issue one action per reply using RUN followed by a space and a command.",
    )
    for instruction in instructions:
        if instruction in system:
            return system.replace(instruction, "Call the shell tool once per step.").replace("RUN cat", "cat")
    raise ValueError("Unknown action protocol")


def request(history: list[dict[str, str]]) -> dict:
    """Reconstruct function messages from commands executed in the simulated workspace."""
    messages: list[dict] = []
    pending = None
    for index, entry in enumerate(history):
        text = entry["content"]
        if entry["role"] == "tool":
            if pending is None:
                raise ValueError("Missing shell call")
            messages.append(dict(entry, tool_call_id=pending))
            pending = None
        elif pending is not None:
            raise ValueError("Missing shell result")
        elif entry["role"] == "assistant" and text.startswith("RUN "):
            pending = f"shell_{index}"
            function = dict(name="shell", arguments=json.dumps({"command": text[4:]}))
            call = dict(id=pending, type="function", function=function)
            messages.append(dict(role="assistant", content=None, tool_calls=[call]))
        else:
            messages.append(entry)
    if pending is not None:
        raise ValueError("Truncated shell history")
    return dict(messages=messages, tools=[SHELL], tool_choice="auto", chat_template_kwargs={"enable_thinking": False})


def action(choice: dict, visible: str) -> str:
    """Accept a single complete function call or the required final acknowledgement."""
    calls = choice["message"].get("tool_calls")
    if not calls:
        return "DONE" if choice["finish_reason"] == "stop" and visible.strip() == "DONE" else ""
    if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
        return ""
    call = calls[0]
    function = call.get("function") or {}
    if call.get("type") != "function" or function.get("name") != "shell":
        return ""
    args = function.get("arguments")
    if not isinstance(args, str):
        return ""
    try:
        obj = json.loads(args, object_pairs_hook=confirmation.unique_object)
    except (ValueError, RecursionError):
        return ""
    if not isinstance(obj, dict) or set(obj) != {"command"}:
        return ""
    command = obj["command"]
    if not isinstance(command, str) or not command.strip() or "\x00" in command:
        return ""
    try:
        command.encode()
    except UnicodeEncodeError:
        return ""
    return "RUN " + command.strip()
