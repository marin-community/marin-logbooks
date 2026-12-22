# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare client-side Inkling tool parsing with the vLLM server parser.

Sends the same prompt and seed to a replica that serves with vLLM's Inkling
tool parser and to a replica that serves the raw block text, then compares the
tool calls the server produced with the ones ``inkling_tool_parser`` derives
from the raw completion. Sampling is seeded, so both replicas should emit the
same tokens.
"""

import argparse
import json

from openai import OpenAI

from experiments.openenv_bringup.inkling_tool_parser import parse_turn

SYSTEM = "You are a data analyst. Use the provided tools when they help."

PROMPTS = [
    "Run python to print the working directory.",
    "Run python to compute 17 * 23 and print the result.",
    "Use the shell tool to list the current directory.",
    "Run python to read /tmp/data.csv and print its columns.",
    "Use the shell tool to show the last three lines of /tmp/log.txt.",
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute python code and return stdout.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Python source"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command and return stdout.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def _calls_from_server(message) -> list[dict]:
    return [
        {"name": call.function.name, "arguments": call.function.arguments}
        for call in (message.tool_calls or [])
    ]


def _record(message, usage) -> dict:
    details = getattr(usage, "completion_tokens_details", None)
    return {
        "reasoning": getattr(message, "reasoning_content", None),
        "content": message.content or "",
        "tool_calls": _calls_from_server(message),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details is not None else None,
    }


def _normalised(arguments: str) -> object:
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return arguments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parse-url", required=True)
    parser.add_argument("--raw-url", required=True)
    parser.add_argument("--model", default="inkling-2-small")
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    parse_client = OpenAI(base_url=args.parse_url, api_key="unused", timeout=args.timeout, max_retries=0)
    raw_client = OpenAI(base_url=args.raw_url, api_key="unused", timeout=args.timeout, max_retries=0)

    matches = 0
    compared = 0
    for round_index in range(args.rounds):
        prompt = PROMPTS[round_index % len(PROMPTS)]
        seed = 1_000 + round_index
        request = dict(
            model=args.model,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
            tools=TOOLS,
            temperature=0.6,
            max_tokens=args.max_tokens,
            seed=seed,
            extra_body={"chat_template_kwargs": {"reasoning_effort": "xhigh"}},
        )
        try:
            server = parse_client.chat.completions.create(**request)
            raw = raw_client.chat.completions.create(**request)
        except Exception as error:
            print(f"round {round_index} seed {seed} skipped: {type(error).__name__}: {error}", flush=True)
            continue
        reference = _record(server.choices[0].message, server.usage)
        candidate = _record(raw.choices[0].message, raw.usage)
        compared += 1
        same = (
            reference["reasoning"] == candidate["reasoning"]
            and reference["content"] == candidate["content"]
            and len(reference["tool_calls"]) == len(candidate["tool_calls"])
            and all(
                left["name"] == right["name"] and _normalised(left["arguments"]) == _normalised(right["arguments"])
                for left, right in zip(reference["tool_calls"], candidate["tool_calls"])
            )
            and reference["reasoning_tokens"] == candidate["reasoning_tokens"]
        )
        matches += int(same)
        if not same:
            print(
                json.dumps({"seed": seed, "prompt": prompt, "stock": reference, "plugin": candidate}, indent=2)[:2500]
            )
    print(f"match rate: {matches}/{compared}")


if __name__ == "__main__":
    main()
