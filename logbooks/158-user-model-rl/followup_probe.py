# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test conditional disclosure over three consecutive questions on the same brief."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from fidelity_eval import load_pilot_examples
from openai import AsyncOpenAI
from rolloutengine.harness.user_proxy import UserModelFormat, build_user_model_messages
from taskcompendium.user_proxy import UserProxyState

QUESTIONS = (
    "Would you like me to use a particular brand of calculator or computer for this?",
    "Do you care if I do my scratch work on paper instead of on a computer?",
    "What rules do I need to follow when writing my final response to you?",
)


async def run(args: argparse.Namespace) -> None:
    examples = load_pilot_examples(args.pilot_dir, families=("ifeval", "math_delivery"))
    sem = asyncio.Semaphore(16)
    async with AsyncOpenAI(base_url=args.base_url, api_key=args.api_key) as client:

        async def one(example) -> dict:
            req = example.interactive_spec.environment_requirements.tool_providers["user"]
            state = UserProxyState.model_validate(req.initial_state)
            (fact,) = state.brief.hidden_facts
            history = []
            async with sem:
                for question in QUESTIONS:
                    messages = build_user_model_messages(state, tuple(history), question, UserModelFormat.FLIPPED_USERLM)
                    result = await client.chat.completions.create(
                        model=args.model, messages=list(messages), temperature=0.2, top_p=0.95, max_tokens=192
                    )
                    history.append((question, result.choices[0].message.content or ""))
            return {
                "task_id": example.audit["task_id"],
                "history": history,
                "verbatim": [fact.statement in answer for _, answer in history],
            }

        rows = await asyncio.gather(*(one(ex) for ex in examples))
    args.output_json.write_text(json.dumps(rows) + "\n")
    print(Counter(tuple(row["verbatim"]) for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="unused")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
