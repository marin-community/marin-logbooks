# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check that a raw-mode Inkling replica still emits tool calls.

vLLM rejects ``tool_choice: "auto"`` when server-side parsing is disabled, but
accepts tools with ``tool_choice: "none"`` and (this build) still renders the
tools into the chat template. This probe asks for a tool call and prints the raw
completion so the client parser can be exercised on real output.
"""

import argparse

from openai import OpenAI

from experiments.openenv_bringup.inkling_tool_parser import parse_turn
from experiments.openenv_bringup.tools_equivalence import PROMPTS, SYSTEM, TOOLS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default="inkling-2-small")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    client = OpenAI(base_url=args.url, api_key="unused", timeout=3600.0)
    for index in range(args.rounds):
        response = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPTS[index % len(PROMPTS)]}],
            tools=TOOLS,
            tool_choice="none",
            temperature=0.6,
            max_tokens=1024,
            extra_body={"chat_template_kwargs": {"reasoning_effort": "xhigh"}},
        )
        message = response.choices[0].message
        raw = message.content or ""
        turn = parse_turn(raw)
        print(f"--- round {index} server_tool_calls={len(message.tool_calls or [])}")
        print(f"raw head: {raw[:600]!r}")
        print(f"parsed tool_calls: {turn.tool_calls}")
        print(f"parsed content: {turn.content[:200]!r} malformed={turn.malformed}")


if __name__ == "__main__":
    main()
