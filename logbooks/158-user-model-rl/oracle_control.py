# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure the cost of deciding to ask, given exact disclosure on every valid question."""

import argparse
import asyncio
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from fidelity_eval import TARGETED_PROBES, load_pilot_examples
from openai import AsyncOpenAI
from paired_rollouts import Attempt, FidelityExample, grade_attempt
from rolloutengine.chat import ChatModel
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.harness.user_proxy import UserModelRequest, UserModelResponse, UserProxyProvider
from rolloutengine.models import Model, ModelRequest, ModelTurn, TokenUsage
from rolloutengine.test_support import tool_call
from shellbox.context import ShellboxContext
from taskcompendium.user_proxy import ASK_USER_TOOL, USER_PROXY_ACTION_INTERFACE, UserProxyState


@dataclass(frozen=True)
class ExactDisclosure:
    statement: str

    async def generate(self, request: UserModelRequest) -> UserModelResponse:
        return UserModelResponse(text=self.statement)

    async def close(self) -> None:
        pass


@dataclass(frozen=True)
class Control:
    task_id: str
    voluntary: Attempt | None
    forced: Attempt


async def run_control(example: FidelityExample, agent: Model, replies: Mapping[str, str] | None = None) -> Control:
    """Use exact disclosure for both policies, or replay a frozen probe after a fixed first question."""
    task = example.interactive_spec
    state = UserProxyState.model_validate(task.environment_requirements.tool_providers["user"].initial_state)
    (fact,) = state.brief.hidden_facts
    task_id = example.audit["task_id"]
    reply = fact.statement if replies is None else replies[task_id]
    provider = UserProxyProvider(ExactDisclosure(reply))
    harness = ShellHarness(command_timeout=None, tools={USER_PROXY_ACTION_INTERFACE: provider})
    engine = RolloutEngine(ShellboxContext(), {"shell": harness})

    async def forced(request: ModelRequest) -> ModelTurn:
        if request.messages[-1]["role"] != "user":
            return await agent(request)
        call = tool_call(ASK_USER_TOOL.name, {"question": TARGETED_PROBES[fact.category]}, call_id="first")
        return ModelTurn(call, (), (), None, "tool_calls", usage=TokenUsage(0, 0))

    voluntary = await grade_attempt(engine, task, agent) if replies is None else None
    forced_attempt = await grade_attempt(engine, task, forced)
    return Control(task_id, voluntary, forced_attempt)


async def run(args: argparse.Namespace) -> None:
    examples = load_pilot_examples(args.pilot_dir, families=("ifeval", "math_delivery"))
    replies = None
    if args.replay is not None:
        rows = json.loads(args.replay.read_text())["results"]
        if [r["task_id"] for r in rows] != [ex.audit["task_id"] for ex in examples]:
            raise ValueError("Recorded probes and controls must cover the same ordered tasks")
        replies = {r["task_id"]: r["targeted_replies"][0] for r in rows}
    sem = asyncio.Semaphore(args.concurrency)
    async with AsyncOpenAI(api_key=args.api_key, base_url=args.base_url) as client:
        agent = ChatModel(client, args.model, max_tokens=2048, extra_body={"temperature": 0.0})

        async def one(example: FidelityExample) -> Control:
            async with sem:
                return await run_control(example, agent, replies)

        results = await asyncio.gather(*(one(ex) for ex in examples))
    args.output_json.write_text(json.dumps([asdict(r) for r in results]) + "\n")
    voluntary = [r.voluntary for r in results if r.voluntary is not None]
    print(
        json.dumps(
            {
                "tasks": len(results),
                "asked": sum(a.questions > 0 for a in voluntary) if voluntary else None,
                "voluntary_passes": sum(a.passed for a in voluntary) if voluntary else None,
                "forced_passes": sum(r.forced.passed for r in results),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Reuse targeted replies from a fidelity JSON for the forced arm.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="unused")
    parser.add_argument("--concurrency", type=int, default=24)
    asyncio.run(run(parser.parse_args()))
