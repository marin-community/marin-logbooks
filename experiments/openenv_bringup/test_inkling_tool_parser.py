# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inkling client-side tool-call parsing."""

import json

from experiments.openenv_bringup.inkling_tool_parser import parse_turn


def test_parses_thinking_content_and_one_tool_call():
    raw = (
        "<|message_model|><|content_thinking|>look at the csv first<|end_message|>"
        '<|content_invoke_tool_json|>{"name": "run_python", "args": {"code": "print(1)\\nprint(2)"}}<|end_message|>'
    )
    turn = parse_turn(raw)
    assert turn.reasoning_content == "look at the csv first"
    assert turn.content == ""
    assert turn.malformed is False
    assert len(turn.tool_calls) == 1
    call = turn.tool_calls[0]
    assert call["function"]["name"] == "run_python"
    assert json.loads(call["function"]["arguments"]) == {"code": "print(1)\nprint(2)"}


def test_keeps_verbatim_arguments_and_separate_text():
    raw = (
        "<|message_model|><|content_text|>I will check the table.<|end_message|>"
        '<|content_invoke_tool_json|>{"name":"query","args":  {"sql":"select 1"}}<|end_message|>'
    )
    turn = parse_turn(raw)
    assert turn.content == "I will check the table."
    assert turn.tool_calls[0]["function"]["name"] == "query"
    assert json.loads(turn.tool_calls[0]["function"]["arguments"]) == {"sql": "select 1"}


def test_multiple_tool_calls_keep_order():
    raw = (
        "<|message_model|>"
        '<|content_invoke_tool_json|>{"name":"a","args":{"x":1}}<|end_message|>'
        '<|content_invoke_tool_json|>{"name":"b","args":{"y":2}}<|end_message|>'
    )
    turn = parse_turn(raw)
    assert [call["function"]["name"] for call in turn.tool_calls] == ["a", "b"]


def test_unterminated_tool_call_is_malformed_and_kept_as_content():
    raw = '<|message_model|><|content_invoke_tool_json|>{"name":"run_python","args":{"code":"print(1)"'
    turn = parse_turn(raw)
    assert turn.malformed is True
    assert turn.tool_calls == []
    assert "run_python" in turn.content


def test_plain_text_without_markers_is_returned_unchanged():
    turn = parse_turn("  42  ")
    assert turn.content == "42"
    assert turn.tool_calls == []
    assert turn.reasoning_content is None


def test_nested_braces_inside_strings_do_not_end_the_object():
    raw = (
        "<|message_model|>"
        '<|content_invoke_tool_json|>{"name":"run","args":{"code":"d = {\\"a\\": 1}\\nprint(d)"}}<|end_message|>'
    )
    turn = parse_turn(raw)
    assert len(turn.tool_calls) == 1
    assert json.loads(turn.tool_calls[0]["function"]["arguments"]) == {"code": 'd = {"a": 1}\nprint(d)'}
