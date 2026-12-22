# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""vLLM reasoning-parser plugin: split Inkling thinking once, in linear time.

The built-in ``inkling`` reasoning parser reaches vLLM's per-chunk Inkling
conversion (`ParserEngine._compute_arg_delta` -> `extract_json_member_object`)
to produce reasoning content and to count reasoning tokens, which is quadratic
in completion length and freezes the API server (STATUS.md, 2026-12-21 freeze
captures, including the `count_reasoning_tokens` path on a plugin replica).

This plugin keeps the same block rules but scans the completion once. Thinking
blocks are `<|content_thinking|>...<|end_message|>`; everything that is not
thinking and not a tool-call payload becomes content.

Load it with::

    --reasoning-parser inkling_linear \
    --reasoning-parser-plugin /app/experiments/openenv_bringup/inkling_linear_reasoning_plugin.py
"""

from __future__ import annotations

from vllm.reasoning.abs_reasoning_parsers import ReasoningParser, ReasoningParserManager

MESSAGE_MODEL = "<|message_model|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
CONTENT_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"
CONTENT_TOOL_ERROR = "<|content_tool_error|>"
END_MESSAGE = "<|end_message|>"

MARKERS = (
    CONTENT_TEXT,
    CONTENT_THINKING,
    CONTENT_INVOKE_TOOL_JSON,
    CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_TOOL_ERROR,
)


def split_blocks(text: str) -> list[tuple[str, str]]:
    """Linear scan into (marker, payload) blocks, ignoring any model prefix."""

    ordered = sorted(MARKERS, key=len, reverse=True)
    blocks: list[tuple[str, str]] = []
    cursor = text.find(MESSAGE_MODEL)
    cursor = 0 if cursor < 0 else cursor + len(MESSAGE_MODEL)
    while cursor < len(text):
        candidates = [(text.find(marker, cursor), marker) for marker in ordered]
        candidates = [(position, marker) for position, marker in candidates if position >= 0]
        if not candidates:
            break
        position, marker = min(candidates)
        payload_start = position + len(marker)
        end = text.find(END_MESSAGE, payload_start)
        following = [text.find(other, payload_start) for other in ordered]
        following = [value for value in following if value >= 0]
        stop = min([value for value in [end, *following] if value >= 0], default=len(text))
        blocks.append((marker, text[payload_start:stop]))
        cursor = stop
    return blocks


def split_reasoning(text: str) -> tuple[str, str]:
    """Return (reasoning, content).

    Thinking regions are cut out; everything else, including the tool-call
    blocks and their markers, is kept verbatim so the tool parser still sees
    exactly what the model emitted.
    """

    reasoning: list[str] = []
    content: list[str] = []
    cursor = 0
    while True:
        start = text.find(CONTENT_THINKING, cursor)
        if start < 0:
            content.append(text[cursor:])
            break
        content.append(text[cursor:start])
        payload_start = start + len(CONTENT_THINKING)
        end = text.find(END_MESSAGE, payload_start)
        if end < 0:
            reasoning.append(text[payload_start:])
            cursor = len(text)
            break
        reasoning.append(text[payload_start:end])
        cursor = end + len(END_MESSAGE)
    return "".join(reasoning), "".join(content)


def count_tokens_in_thinking(tokenizer, token_ids) -> int:
    """Tokens whose text falls inside a thinking block, counted in one pass."""

    in_thinking = False
    counted = 0
    pending = ""
    for token_id in token_ids:
        piece = tokenizer.decode([token_id], skip_special_tokens=False)
        pending += piece
        # Resolve state changes visible in this token, then count it if inside.
        while pending:
            if in_thinking:
                end = pending.find(END_MESSAGE)
                if end < 0:
                    break
                in_thinking = False
                pending = pending[end + len(END_MESSAGE) :]
            else:
                start = pending.find(CONTENT_THINKING)
                if start < 0:
                    pending = pending[-len(CONTENT_THINKING) :]
                    break
                in_thinking = True
                pending = pending[start + len(CONTENT_THINKING) :]
        if in_thinking and CONTENT_THINKING not in piece:
            counted += 1
    return counted


@ReasoningParserManager.register_module("inkling_linear")
class InklingLinearReasoningParser(ReasoningParser):
    """Inkling reasoning split that never uses the per-chunk engine path."""

    engine_based_streaming = False

    def __init__(self, tokenizer, *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        # Incremental state so this stays O(total tokens): the serving layer
        # calls is_reasoning_end with the whole prefix on every chunk, and
        # decoding that prefix each time is the quadratic pattern we are here
        # to remove.
        self._seen_tokens = 0
        self._inside_thinking = False

    def adjust_request(self, request):
        # The engine-based Inkling parser sets this in ParserEngine.adjust_request;
        # without it the server strips the model's block markers from the output
        # text before any parser sees them, which silently disables tool calls.
        request.skip_special_tokens = False
        return request

    def is_reasoning_end(self, input_ids) -> bool:
        ids = list(input_ids)
        if len(ids) < self._seen_tokens:
            self._seen_tokens = 0
            self._inside_thinking = False
        fresh = ids[self._seen_tokens :]
        if fresh:
            text = self.model_tokenizer.decode(fresh, skip_special_tokens=False)
            last_start = text.rfind(CONTENT_THINKING)
            last_end = text.rfind(END_MESSAGE)
            if last_start >= 0 or last_end >= 0:
                self._inside_thinking = last_start > last_end
            self._seen_tokens = len(ids)
        return not self._inside_thinking

    def extract_reasoning(self, model_output: str, request=None):
        reasoning, content = split_reasoning(model_output)
        return (reasoning or None), content

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids=None,
        current_token_ids=None,
        delta_token_ids=None,
    ):
        return None

    def count_reasoning_tokens(self, token_ids) -> int:
        return count_tokens_in_thinking(self.model_tokenizer, list(token_ids))


def in_open_thinking_block(text: str) -> bool:
    last_open = text.rfind(CONTENT_THINKING)
    if last_open < 0:
        return False
    return text.find(END_MESSAGE, last_open) < 0
