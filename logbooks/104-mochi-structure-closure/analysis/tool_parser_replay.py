# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise installed vLLM parser APIs on explicitly reconstructed archived replies."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager
from vllm.parser.abstract_parser import DelegatingParser
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser

TOKENIZER = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
START = "<|start_think|>"
END = "<|end_think|>"
TOOL = '<tool_call>{"name":"read","arguments":{"path":"fixture.py"}}</tool_call>'
EXPECTED_HERMES_SHA256 = "5f92ff06b90a080341c9a313349cb7401064dd65de728306d9f475ba770fa8bb"
EXPECTED_DELEGATING_SHA256 = "543860ba3b779367611450e6721f8b3232619aab21357eec8e639e95e2c181a8"


def reply_variants(row: dict) -> list[tuple[str, str]]:
    reasoning, content = row["reasoning"], row["content"]
    if not reasoning:
        return [("content_as_retained", content)]
    raw = START + reasoning + (END + content if content else "")
    variants = [("explicit_span_reconstruction", raw)]
    if "<tool_call>" in reasoning:
        position = raw.index("<tool_call>")
        variants.append(("counterfactual_close_before_tool", raw[:position] + END + raw[position:]))
    return variants


def replay(
    text: str, chunk_size: int, request: ChatCompletionRequest, parser_class: type, tokenizer, prompt_ids
) -> dict:
    parser = parser_class(tokenizer, tools=request.tools, chat_template_kwargs={"enable_thinking": True})
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if tokenizer.decode(tokens, skip_special_tokens=False) != text:
        raise ValueError("Fixture does not survive an exact tokenizer round trip")
    if chunk_size == 0:
        reasoning, content, calls = parser.parse(text, request, enable_auto_tools=True, model_output_token_ids=tokens)
        return {
            "reasoning_has_tool": "<tool_call>" in (reasoning or ""),
            "content_has_tool": "<tool_call>" in (content or ""),
            "calls": [call.model_dump(mode="json") for call in calls or []],
        }
    deltas = []
    previous = ""
    previous_end = 0
    for end in range(chunk_size, len(tokens) + chunk_size, chunk_size):
        end = min(end, len(tokens))
        current = tokenizer.decode(tokens[:end], skip_special_tokens=False)
        # A token boundary can split a UTF-8 code point. Emit after the complete code point,
        # rather than feeding a temporary replacement character to the parser.
        if not text.startswith(current):
            continue
        if not current.startswith(previous):
            raise ValueError("Decoded fixture does not preserve its previously emitted prefix")
        delta = parser.parse_delta(
            current[len(previous) :], tokens[previous_end:end], request, prompt_ids, finished=end == len(tokens)
        )
        if delta is not None:
            deltas.append(delta.model_dump(mode="json", exclude_none=True))
        previous = current
        previous_end = end
    reason = "".join(delta.get("reasoning") or "" for delta in deltas)
    content = "".join(delta.get("content") or "" for delta in deltas)
    calls = {}
    for delta in deltas:
        for call in delta.get("tool_calls") or []:
            function = call.get("function") or {}
            result = calls.setdefault(call["index"], {"name": "", "arguments": ""})
            result["name"] += function.get("name") or ""
            result["arguments"] += function.get("arguments") or ""
    return {
        "reasoning_has_tool": "<tool_call>" in reason,
        "content_has_tool": "<tool_call>" in content,
        "calls": list(calls.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--plugin", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-version", required=True)
    args = parser.parse_args()
    version = importlib.metadata.version("vllm")
    if version != args.expected_version:
        raise ValueError(f"Unexpected installed vLLM version: {version}")
    hermes_sha = hashlib.sha256(Path(inspect.getfile(Hermes2ProToolParser)).read_bytes()).hexdigest()
    delegating_sha = hashlib.sha256(Path(inspect.getfile(DelegatingParser)).read_bytes()).hexdigest()
    if (hermes_sha, delegating_sha) != (EXPECTED_HERMES_SHA256, EXPECTED_DELEGATING_SHA256):
        raise ValueError("Installed parser source differs from the pinned historical source")
    spec = importlib.util.spec_from_file_location("mochi_pinned_multi_think", args.plugin)
    assert spec is not None and spec.loader is not None
    plugin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plugin)
    parser_class = ParserManager.get_parser(
        tool_parser_name="hermes", reasoning_parser_name="grug_multi_think", enable_auto_tools=True
    )
    assert parser_class is not None
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, revision=TOKENIZER_REVISION)
    # Permissive schemas expose parsing only; these are not recovered historical tool contracts.
    tools = [
        {"type": "function", "function": {"name": name, "parameters": {"type": "object", "additionalProperties": True}}}
        for name in ["read", "bash", "write", "edit"]
    ]
    messages = [{"role": "user", "content": "Use the appropriate tool to inspect fixture.py."}]
    prompt_ids = tokenizer.apply_chat_template(
        messages, tools=tools, add_generation_prompt=True, enable_thinking=True, return_dict=False
    )
    if not isinstance(prompt_ids, list) or not all(isinstance(token, int) for token in prompt_ids):
        raise ValueError("Normal chat rendering must return a flat prompt token-ID list")
    fixtures = [
        ("control_valid_transition", START + "Plan" + END + TOOL),
        ("control_unclosed_transition", START + "Plan" + TOOL),
        ("control_invalid_json", START + "Plan" + END + TOOL.replace("}}</tool_call>", "}}}</tool_call>")),
        ("control_no_tool", START + "Plan" + END + "A final answer."),
    ]
    for row in json.loads(args.input.read_text()):
        fixtures.extend((row["task_id"] + "/" + label, text) for label, text in reply_variants(row))
    rows = []
    for label, text in fixtures:
        for chunk in [0, 1, 7, 64]:
            request = ChatCompletionRequest(
                model="mochi",
                messages=messages,
                tools=tools,
                tool_choice="auto",
                stream=chunk != 0,
                skip_special_tokens=False,
                chat_template_kwargs={"enable_thinking": True},
            )
            result = replay(text, chunk, request, parser_class, tokenizer, prompt_ids)
            json_argument_objects = 0
            for call in result["calls"]:
                try:
                    arguments = json.loads(call["arguments"])
                except json.JSONDecodeError:
                    continue
                json_argument_objects += isinstance(arguments, dict)
            rows.append(
                {
                    "fixture": label,
                    "chunk_tokens": chunk,
                    "raw_fixture_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "json_argument_objects": json_argument_objects,
                    **result,
                }
            )
            args.output.write_text(json.dumps({"complete": False, "rows": rows}, indent=2) + "\n")
    control = {row["fixture"]: row for row in rows if row["chunk_tokens"] == 0 and row["fixture"].startswith("control_")}
    controls_pass = (
        len(control["control_valid_transition"]["calls"]) == 1
        and not control["control_invalid_json"]["calls"]
        and not control["control_no_tool"]["calls"]
        and all(len(row["calls"]) == 1 for row in rows if row["fixture"] == "control_valid_transition")
        and all(row["json_argument_objects"] == 1 for row in rows if row["fixture"] == "control_valid_transition")
        and all(not row["calls"] for row in rows if row["fixture"] == "control_no_tool")
    )
    result = {
        "interpretation": (
            "Full parser API execution on retained fields/reconstructed fixtures; "
            "NOT recovered raw historical replies or engine generation"
        ),
        "request_schemas": "Permissive parser-only fixtures, not historical schemas or semantic/action acceptance",
        "vllm_version": version,
        "installed_dependencies": {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()},
        "controls_pass": controls_pass,
        "complete": True,
        "plugin_sha256": hashlib.sha256(args.plugin.read_bytes()).hexdigest(),
        "hermes_sha256": hermes_sha,
        "delegating_parser_sha256": delegating_sha,
        "tokenizer": TOKENIZER,
        "tokenizer_revision": TOKENIZER_REVISION,
        "rows": rows,
        "counts": dict(Counter(f"chunk{row['chunk_tokens']}/calls{len(row['calls'])}" for row in rows)),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not controls_pass:
        raise ValueError("Pinned parser failed a valid-transition or no-tool control; receipt preserved")


if __name__ == "__main__":
    main()
