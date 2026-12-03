# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Describe archived terminal tool-call failures without reconstructing lost tokens."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

TOOL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def terminal_features(trace: dict, attempt: dict) -> dict:
    """Keep observed channel/JSON evidence separate from unavailable raw-token attribution."""
    turn = [turn for turn in trace["turns"] if turn["kind"] == "agent"][-1]
    message = trace["messages"][turn["message"]]
    content = message.get("content") or ""
    if not isinstance(content, str):
        raise ValueError("Expected the archived assistant's text content")
    reasoning = turn.get("reasoning") or ""
    channels = {"reasoning": reasoning, "content": content}
    present = [name for name, text in channels.items() if "<tool_call>" in text]
    if len(present) != 1:
        raise ValueError(f"Expected exactly one channel containing tool tags: {trace['task_id']}")
    channel = present[0]
    text = channels[channel]
    blocks = TOOL_BLOCK.findall(text)
    invalid_json = 0
    invalid_envelopes = 0
    for block in blocks:
        try:
            call = json.loads(block)
        except json.JSONDecodeError:
            invalid_json += 1
            continue
        if not (
            isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict)
        ):
            invalid_envelopes += 1
    incomplete_tags = text.count("<tool_call>") != len(blocks)
    if invalid_json:
        payload = "invalid_json"
    elif incomplete_tags:
        payload = "incomplete_tags"
    elif invalid_envelopes:
        payload = "invalid_envelope"
    else:
        payload = "valid_envelopes_unparsed"
    source_turns = [step["turn"] for conversation in attempt["conversations"] for step in conversation["steps"]]
    return {
        "task_id": trace["task_id"],
        "terminal_turn": turn["n"],
        "channel": channel,
        "payload_class": payload,
        "complete_blocks": len(blocks),
        "invalid_json_blocks": invalid_json,
        "invalid_envelopes": invalid_envelopes,
        "incomplete_tags": incomplete_tags,
        "quote_before_first_tool": text[: text.index("<tool_call>")].rstrip().endswith(('"', "'")),
        "parsed_tool_calls": len(message.get("tool_calls") or []),
        "stop_reason": turn.get("stop_reason"),
        "completion_tokens": turn.get("usage", {}).get("completion_tokens"),
        "terminal_raw_tokens_available": bool(source_turns[-1]["response_token_ids"]),
        "any_raw_tokens_available": any(step["response_token_ids"] for step in source_turns),
        "source_archive_commit": trace["source"]["commit_id"],
        "source_blob": trace["source"]["blob"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--attempts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.traces.glob("*.json")):
        attempt_path = args.attempts / path.name
        row = terminal_features(json.loads(path.read_text()), json.loads(attempt_path.read_text()))
        row["trace_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        row["attempt_sha256"] = hashlib.sha256(attempt_path.read_bytes()).hexdigest()
        rows.append(row)
    receipt = {
        "method": "Observed parsed channels and strict JSON/envelope checks; not historical parser replay",
        "primary_class_order": ["invalid_json", "incomplete_tags", "invalid_envelope", "valid_envelopes_unparsed"],
        "counts": dict(Counter(f"{row['channel']}/{row['payload_class']}" for row in rows)),
        "trace_count": len(rows),
        "terminal_raw_tokens_available": sum(row["terminal_raw_tokens_available"] for row in rows),
        "rows": rows,
    }
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
