# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from tool_failure_taxonomy import terminal_features


def _archive(content, reasoning):
    trace = {
        "task_id": "fixture",
        "messages": [{"role": "assistant", "content": content}],
        "turns": [{"kind": "agent", "message": 0, "n": 1, "reasoning": reasoning, "stop_reason": "stop"}],
        "source": {"commit_id": "frozen", "blob": "fixture"},
    }
    attempt = {"conversations": [{"steps": [{"turn": {"response_token_ids": []}}]}]}
    return terminal_features(trace, attempt)


def test_valid_tool_payload_in_reasoning_does_not_prove_a_missing_closer():
    row = _archive("", 'Inspect it."<tool_call>{"name":"read","arguments":{"path":"a.py"}}</tool_call>')
    assert (row["channel"], row["payload_class"]) == ("reasoning", "valid_envelopes_unparsed")
    assert row["quote_before_first_tool"]
    assert not row["terminal_raw_tokens_available"]


def test_content_payload_errors_are_not_classified_as_reasoning_failures():
    invalid = _archive('<tool_call>{"name":"read","arguments":{"path":"a.py"}}}</tool_call>', "")
    incomplete = _archive('<tool_call>{"name":"read","arguments":{"path":"a.py"}}', "")
    envelope = _archive('<tool_call>{"name":"read","path":"a.py"}</tool_call>', "")
    assert [(row["channel"], row["payload_class"]) for row in [invalid, incomplete, envelope]] == [
        ("content", "invalid_json"),
        ("content", "incomplete_tags"),
        ("content", "invalid_envelope"),
    ]
