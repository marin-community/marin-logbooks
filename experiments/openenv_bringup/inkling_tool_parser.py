# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Parse Inkling raw completions into reasoning, content and tool calls.

Serving with vLLM's ``inkling`` tool parser freezes the API server: the parser
re-scans the whole accumulated completion for every incremental chunk, on the
event-loop thread, holding the GIL (see STATUS.md, freeze captures of
2026-12-21). Serving without ``--enable-auto-tool-choice`` makes vLLM return the
model's raw text instead, so the rollout client does the same conversion once
per final completion, off the server.

The wire format is the model's own block syntax::

    <|message_model|><|content_thinking|>...<|end_message|><|content_text|>...
    <|content_invoke_tool_json|>{"name": "run_python", "args": {...}}<|end_message|>

Tool arguments keep the model's verbatim text, which is what the server emitted
as ``arguments``. Parsing is fail-closed: on anything unexpected it returns the
text as plain content and reports no tool calls, so a malformed call scores as a
malformed call rather than a pass.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

MESSAGE_MODEL = "<|message_model|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
CONTENT_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"
CONTENT_TOOL_ERROR = "<|content_tool_error|>"
END_MESSAGE = "<|end_message|>"

BLOCK_MARKERS = (
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_TOOL_ERROR,
)
JSON_WHITESPACE = " \t\n\r"
PARSE_TIME_LIMIT_S = 30.0


@dataclass(frozen=True)
class InklingTurn:
    """One parsed assistant turn."""

    content: str
    reasoning_content: str | None
    tool_calls: list[dict] = field(default_factory=list)
    malformed: bool = False


def _argument_span(raw: str, key: str = "args") -> str | None:
    """Verbatim text of the top-level ``key`` value, honouring strings and escapes."""

    depth = 0
    in_string = False
    escape = False
    string_start = -1
    last_string: str | None = None
    for index, char in enumerate(raw):
        if escape:
            escape = False
            continue
        if in_string:
            if char == "\\":
                escape = True
            elif char == '"':
                in_string = False
                if depth == 1:
                    last_string = raw[string_start + 1 : index]
            continue
        if char == '"':
            in_string = True
            string_start = index
        elif char == ":" and depth == 1 and last_string == key:
            value_start = index + 1
            while value_start < len(raw) and raw[value_start] in JSON_WHITESPACE:
                value_start += 1
            if value_start >= len(raw):
                return None
            return raw[value_start:]
        elif char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
    return None


def _object_end(raw: str) -> int | None:
    """Index just past the balanced object that starts at ``raw[0]``."""

    depth = 0
    in_string = False
    escape = False
    for index, char in enumerate(raw):
        if escape:
            escape = False
            continue
        if in_string:
            if char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def _blocks(text: str) -> list[tuple[str, str]]:
    """Split text into (marker, payload) blocks, skipping the model prefix."""

    markers = sorted(BLOCK_MARKERS, key=len, reverse=True)
    blocks: list[tuple[str, str]] = []
    cursor = text.find(MESSAGE_MODEL)
    cursor = 0 if cursor < 0 else cursor + len(MESSAGE_MODEL)
    while cursor < len(text):
        positions = [(text.find(marker, cursor), marker) for marker in markers]
        positions = [(position, marker) for position, marker in positions if position >= 0]
        if not positions:
            break
        position, marker = min(positions)
        payload_start = position + len(marker)
        end = text.find(END_MESSAGE, payload_start)
        following = [text.find(other, payload_start) for other in markers]
        following = [value for value in following if value >= 0]
        stop = min([value for value in [end, *following] if value >= 0], default=len(text))
        blocks.append((marker, text[payload_start:stop]))
        cursor = stop
    return blocks


def parse_turn(raw: str, tool_name_hint: str | None = None) -> InklingTurn:
    """Convert one raw Inkling completion into an assistant turn."""

    deadline = time.monotonic() + PARSE_TIME_LIMIT_S
    if not raw:
        return InklingTurn(content="", reasoning_content=None)
    reasoning: list[str] = []
    contents: list[str] = []
    tool_calls: list[dict] = []
    malformed = False
    for marker, payload in _blocks(raw):
        if time.monotonic() > deadline:
            return InklingTurn(content=raw, reasoning_content=None, malformed=True)
        if marker == CONTENT_THINKING:
            reasoning.append(payload)
        elif marker in (CONTENT_TEXT, CONTENT_INVOKE_TOOL_TEXT):
            contents.append(payload)
        elif marker == CONTENT_TOOL_ERROR:
            malformed = True
        elif marker == CONTENT_INVOKE_TOOL_JSON:
            call = _parse_tool_call(payload, tool_name_hint, len(tool_calls))
            if call is None:
                malformed = True
                contents.append(payload)
            else:
                tool_calls.append(call)
    content = "".join(contents).strip()
    if not any(marker != MESSAGE_MODEL for marker, _ in _blocks(raw)) and tool_calls == [] and not content:
        # No recognisable block syntax: hand the raw text back untouched.
        return InklingTurn(content=raw.strip(), reasoning_content=None, malformed=malformed)
    return InklingTurn(
        content=content,
        reasoning_content="".join(reasoning) or None,
        tool_calls=tool_calls,
        malformed=malformed,
    )


def _parse_tool_call(payload: str, tool_name_hint: str | None, index: int) -> dict | None:
    text = payload.strip()
    if not text.startswith("{"):
        return None
    end = _object_end(text)
    if end is None:
        return None
    body = text[:end]
    span = _argument_span(body)
    if span is None:
        return None
    try:
        wrapper = json.loads(body)
    except json.JSONDecodeError:
        name = _first_string_member(body, "name") or tool_name_hint
        if name is None:
            return None
        return {
            "id": f"call_{index}",
            "type": "function",
            "function": {"name": name, "arguments": span.rstrip()},
        }
    name = wrapper.get("name") or tool_name_hint
    if not isinstance(name, str):
        return None
    arguments = wrapper.get("args", wrapper.get("arguments"))
    if isinstance(arguments, (dict, list)):
        rendered = json.dumps(arguments, separators=(",", ":"))
    elif isinstance(arguments, str):
        rendered = arguments
    else:
        rendered = span.rstrip()
    return {
        "id": f"call_{index}",
        "type": "function",
        "function": {"name": name, "arguments": rendered},
    }


def _first_string_member(body: str, key: str) -> str | None:
    needle = f'"{key}"'
    position = body.find(needle)
    if position < 0:
        return None
    colon = body.find(":", position + len(needle))
    if colon < 0:
        return None
    start = body.find('"', colon + 1)
    if start < 0:
        return None
    escape = False
    for index in range(start + 1, len(body)):
        char = body[index]
        if escape:
            escape = False
        elif char == "\\":
            escape = True
        elif char == '"':
            return body[start + 1 : index]
    return None
