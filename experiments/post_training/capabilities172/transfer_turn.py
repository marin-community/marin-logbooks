# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run or replay bounded transfer episodes with the pinned Snowball chat protocol."""

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum

from levanter.tokenizers import MarinTokenizer

from .booking import _unique
from .release_meter import END_THINK, Usage, count_output
from .release_practice import MAX_TOKENS
from .transfer_state import MAX_TURNS, PER_FAMILY, SEED, Episode

CONTEXT = 73728
EOS = {128001, 128009}
OPEN = "<tool_call>"
CLOSE = "</tool_call>"


class End(StrEnum):
    SUCCESS = "success"
    WRONG = "wrong_or_premature"
    INVALID = "invalid_action"
    BOUNDARY = "invalid_reasoning"
    LIMIT = "budget"


@dataclass(frozen=True)
class Result:
    end: End
    usage: tuple[Usage, ...]
    repeated: int


def prompt_ids(tokenizer: MarinTokenizer, options: dict) -> list[int]:
    """Match vLLM's conversion of string arguments to objects before template rendering."""
    messages = deepcopy(options["messages"])
    for message in messages:
        for call in message.get("tool_calls", []):
            function = call["function"]
            function["arguments"] = json.loads(function["arguments"], object_pairs_hook=_unique)
    return tokenizer.apply_chat_template(
        messages,
        tools=options.get("tools"),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=False,
        **options["chat_template_kwargs"],
    )


def measured(response: dict, expected: list[int], remaining: int) -> Usage:
    """Reject prompt drift and incomplete counters. Hermes can mask a length stop with tool_calls."""
    (choice,) = response["choices"]
    tokens = choice["token_ids"]
    finish = choice["finish_reason"]
    counts = response["usage"]
    if response["prompt_token_ids"] != expected or counts["prompt_tokens"] != len(expected):
        raise ValueError("Served prompt changed")
    if not tokens or len(tokens) > remaining or len(tokens) != counts["completion_tokens"]:
        raise ValueError("Unexpected generation count")
    if finish not in {"length", "stop", "tool_calls"}:
        raise ValueError("Unknown termination")
    if finish == "tool_calls" and len(tokens) == remaining and tokens[-1] not in EOS:
        finish = "length"
    return count_output(tokens, finish)


def action(episode: Episode, raw: str, message: dict) -> tuple[Episode, list[dict]]:
    """Require one intact call in the original output and agreement with the server parser."""
    calls = message.get("tool_calls") or []
    if len(calls) != 1 or raw.count(OPEN) != 1 or raw.count(CLOSE) != 1 or not raw.rstrip().endswith(CLOSE):
        raise ValueError("Expected one complete terminal call")
    prefix, payload = raw.rstrip().removesuffix(CLOSE).split(OPEN)
    if prefix.rfind("<|start_think|>") > prefix.rfind("<|end_think|>"):
        raise ValueError("Call inside reasoning")
    body = json.loads(payload, object_pairs_hook=_unique)
    if not isinstance(body, dict) or body.keys() != {"name", "arguments"} or not isinstance(body["name"], str):
        raise ValueError("Malformed action")
    call = calls[0]
    function = call["function"]
    args = function["arguments"]
    if call["type"] != "function" or function["name"] != body["name"] or json.loads(args) != body["arguments"]:
        raise ValueError("Server and raw action disagree")
    successor, reply = episode.step(body["name"], args)
    # Keep the complete prefix including reasoning. Normalize random IDs for paired replay.
    identifier = f"call_{successor.calls}"
    assistant = {
        "role": "assistant",
        "content": prefix,
        "tool_calls": [{"id": identifier, "type": "function", "function": function}],
    }
    tool = {"role": "tool", "tool_call_id": identifier, "content": reply}
    return successor, [assistant, tool]


def play(index: int, episode: Episode, tokenizer: MarinTokenizer, submit: Callable[[int, dict], dict]) -> Result:
    """Collect every turn through a write-once transport, or verify stored responses in the same order."""
    if not 0 <= index < 2 * PER_FAMILY:
        raise ValueError("Expected a zero-based stateful case index")
    initial = episode.initial()
    messages = initial["messages"]
    counts = []
    remaining = MAX_TOKENS
    repeated = 0
    end = End.LIMIT
    for turn in range(MAX_TURNS):
        slot = MAX_TURNS * index + turn
        options = {
            "messages": messages,
            "tools": initial["tools"],
            "tool_choice": "auto",
            "chat_template_kwargs": {},
            "temperature": 1.0,
            "top_p": 1.0,
            "return_token_ids": True,
            "seed": SEED + slot,
            "max_tokens": remaining,
        }
        prompt = prompt_ids(tokenizer, options)
        if len(prompt) + remaining > CONTEXT:
            raise ValueError("Context overflow")
        response = submit(slot, options)
        usage = measured(response, prompt, remaining)
        counts.append(usage)
        remaining -= usage.generated
        choice = response["choices"][0]
        message = choice["message"]
        tokens = choice["token_ids"]
        if usage.unclosed or usage.malformed:
            end = End.BOUNDARY
            break
        if usage.cutoffs:
            break
        if tokens[-1] not in EOS:
            end = End.INVALID
            break
        raw = tokenizer.decode(tokens[:-1], skip_special_tokens=False)
        if choice["finish_reason"] == "stop":
            if message.get("tool_calls") or OPEN in raw or CLOSE in raw:
                end = End.INVALID
                break
            start = len(tokens) - tokens[::-1].index(END_THINK) if END_THINK in tokens else 0
            visible = tokenizer.decode(tokens[start:-1], skip_special_tokens=False)
            end = End.SUCCESS if episode.state.success(visible) else End.WRONG
            break
        if not remaining or turn == MAX_TURNS - 1:
            break
        try:
            successor, exchange = action(episode, raw, message)
        except (ValueError, RecursionError):
            end = End.INVALID
            break
        repeated += int(successor.state == episode.state)
        episode = successor
        messages = [*messages, *exchange]
    return Result(end, tuple(counts), repeated)
