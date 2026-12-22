# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""vLLM tool-parser plugin: parse Inkling tool calls once, on the final text.

Serving with vLLM's built-in ``inkling`` tool parser freezes the API server: the
parser re-scans the whole accumulated completion for every incremental chunk, on
the event-loop thread, holding the GIL (see the freeze captures of 2026-12-21 in
STATUS.md). The built-in parser must stay enabled, because the chat template only
renders the tool-call scaffolding when auto tool choice and a tool parser are
configured; disabling it changes what the model emits.

This plugin is registered in place of the built-in parser. It reports no
streaming deltas, so nothing is parsed per chunk, and converts the final text
once in ``extract_tool_calls`` with a wall-clock limit. A parse that fails or
exceeds the limit yields a malformed call: no tool calls, text kept as content.

Load it with::

    --enable-auto-tool-choice --tool-call-parser inkling_raw \
    --tool-parser-plugin /app/experiments/openenv_bringup/inkling_raw_plugin.py

The worker container mounts this repository at /app, so the path is stable.
"""

from __future__ import annotations

import json
import time

from vllm.entrypoints.generate.base.protocol import ExtractedToolCallInformation, FunctionCall, ToolCall
from vllm.tool_parsers.abstract_tool_parser import ToolParser, ToolParserManager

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


def parse_tool_calls(text: str) -> tuple[list[dict], str, bool]:
    """Return (tool calls, remaining content, malformed) for one completion."""

    deadline = time.monotonic() + PARSE_TIME_LIMIT_S
    calls: list[dict] = []
    contents: list[str] = []
    malformed = False
    for marker, payload in _blocks(text):
        if time.monotonic() > deadline:
            return [], text.strip(), True
        if marker in (CONTENT_TEXT, CONTENT_INVOKE_TOOL_TEXT):
            contents.append(payload)
        elif marker == CONTENT_TOOL_ERROR:
            malformed = True
        elif marker == CONTENT_INVOKE_TOOL_JSON:
            call = _parse_one(payload, len(calls))
            if call is None:
                malformed = True
                contents.append(payload)
            else:
                calls.append(call)
    return calls, "".join(contents).strip(), malformed


def _parse_one(payload: str, index: int) -> dict | None:
    body = payload.strip()
    if not body.startswith("{"):
        return None
    end = _object_end(body)
    if end is None:
        return None
    body = body[:end]
    span = _argument_span(body)
    if span is None:
        return None
    try:
        wrapper = json.loads(body)
    except json.JSONDecodeError:
        return None
    name = wrapper.get("name")
    if not isinstance(name, str):
        return None
    arguments = wrapper.get("args", wrapper.get("arguments"))
    if isinstance(arguments, (dict, list)):
        rendered = json.dumps(arguments, separators=(",", ":"))
    elif isinstance(arguments, str):
        rendered = arguments
    else:
        rendered = span.rstrip()
    return {"name": name, "arguments": rendered, "index": index}


@ToolParserManager.register_module("inkling_raw")
class InklingRawToolParser(ToolParser):
    """Parse Inkling tool calls once from the final completion."""

    supports_required_and_named = False

    def __init__(self, tokenizer=None, tools=None):
        super().__init__(tokenizer, tools)

    def adjust_request(self, request):
        # Keep the Inkling block markers in the decoded text; the stock parser
        # engine sets this and the tool parser needs the markers to find calls.
        request.skip_special_tokens = False
        return request

    def extract_tool_calls(self, model_output: str, request=None) -> ExtractedToolCallInformation:
        calls, content, malformed = parse_tool_calls(model_output)
        tool_calls = [
            ToolCall(
                id=f"call_{index}",
                type="function",
                function=FunctionCall(name=call["name"], arguments=call["arguments"]),
            )
            for index, call in enumerate(calls)
        ]
        if not tool_calls:
            return ExtractedToolCallInformation(tools_called=False, tool_calls=[], content=model_output)
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=tool_calls,
            content=content or None,
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids=None,
        current_token_ids=None,
        delta_token_ids=None,
        request=None,
    ):
        return None
