# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.reap.tool_calls import call_prompts, grade, tool_schemas

TOOL = {"type": "function", "function": {"name": "read", "parameters": {"required": ["path"]}}}


def test_schemas_come_from_the_offered_tools():
    system = f"Call as <tool_call>x</tool_call>. <tools>\n{json.dumps(TOOL)}\n{json.dumps({'name': 'list'})}\n</tools>"
    assert tool_schemas(system) == {"read": ["path"], "list": []}


@pytest.mark.parametrize(
    ("reply", "outcome"),
    [
        ('<tool_call>\n{"name": "read", "arguments": {"path": "a"}}\n</tool_call>', "usable"),
        ("I am done.", "no call"),
        ('<tool_call>{"name": "read"', "call not closed"),
        ("<tool_call>read a</tool_call>", "not JSON"),
        ('<tool_call>{"name": "write", "arguments": {}}</tool_call>', "unknown tool"),
        ('<tool_call>{"name": "read", "arguments": {}}</tool_call>', "missing arguments"),
    ],
)
def test_a_reply_gets_its_first_fault(reply, outcome):
    assert grade(reply, {"read": ["path"]}) == outcome


def test_a_prompt_ends_after_the_header_of_a_complete_calling_turn():
    user, plain, calling = [128006, 1, 128007, 2, 5, 128009], [128006, 3, 128007, 2, 6, 128009], [128006, 3, 128007, 2]
    tokens = user + plain + [*calling, 128005, 7, 128011, 128009] + [*calling, 128005, 7]
    assert call_prompts(tokens) == [len(user) + len(plain) + 4]
