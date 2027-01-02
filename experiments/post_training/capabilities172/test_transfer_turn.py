# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from .release_meter import END_THINK, START_THINK
from .release_practice import verify_counts
from .transfer_state import Episode, Workspace
from .transfer_turn import action, measured


def response(tokens, finish):
    return {
        "choices": [{"token_ids": tokens, "finish_reason": finish}],
        "usage": {"prompt_tokens": 2, "completion_tokens": len(tokens)},
        "prompt_token_ids": [1, 2],
    }


def test_hermes_at_budget_and_failed_turn_are_both_charged():
    first = measured(response([START_THINK, 7, END_THINK, 9, 128009], "tool_calls"), [1, 2], 8)
    last = measured(response([1, 2, 3], "tool_calls"), [1, 2], 3)
    counters = dict(native=8, generated=8, reasoning=1, requests=2, with_reasoning=1, unclosed=0, malformed=0, cutoffs=1)
    before = dict.fromkeys(counters, 0)
    assert verify_counts(before, counters, [first, last])["generated"] == 8
    with pytest.raises(ValueError, match="Counter mismatch"):
        verify_counts(before, counters, [first])
    eos = measured(response([7, 128009], "tool_calls"), [1, 2], 2)
    assert not eos.cutoffs


def test_replay_rejects_drift_and_overrun():
    data = response([3, 4], "stop")
    with pytest.raises(ValueError, match="prompt"):
        measured(data, [2, 1], 2)
    with pytest.raises(ValueError, match="generation"):
        measured(data, [1, 2], 1)
    data["usage"]["completion_tokens"] = 3
    with pytest.raises(ValueError, match="generation"):
        measured(data, [1, 2], 3)


def workspace():
    return Episode(Workspace({"a": {"P": 3}, "b": {"P": 2}}, 5))


def listing():
    return {"type": "function", "id": "random", "function": {"name": "ls", "arguments": "{}"}}


def test_history_preserves_reasoning_and_normalizes_call_id():
    prefix = "<|start_think|>inspect<|end_think|>"
    raw = prefix + '<tool_call>{"name":"ls","arguments":{}}</tool_call>'
    after, (assistant, tool) = action(workspace(), raw, {"tool_calls": [listing()]})
    assert assistant["content"] == prefix
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "call_1"
    assert json.loads(tool["content"]) == ["a", "b"]
    after.step("cat", '{"path":"a"}')


@pytest.mark.parametrize(
    "raw",
    [
        '<tool_call>{"name":"ls","arguments":{}}',
        '<tool_call>{"name":"ls","arguments":{}}</tool_call>more',
        '<tool_call>{"name":"cat","name":"ls","arguments":{}}</tool_call>',
        '<tool_call>{"name":"ls","arguments":{"path":"a"}}</tool_call>',
        '<|start_think|><tool_call>{"name":"ls","arguments":{}}</tool_call>',
        '<tool_call>{"name":"ls","arguments":{}}</tool_call>' * 2,
    ],
)
def test_raw_call_must_be_intact_even_when_parser_returns_one_call(raw):
    with pytest.raises(ValueError):
        action(workspace(), raw, {"tool_calls": [listing()]})
