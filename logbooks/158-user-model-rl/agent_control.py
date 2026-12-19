# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect verified train completions or measure unnecessary questions on fully specified eval tasks."""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from fidelity_eval import load_pilot_examples
from openai import AsyncOpenAI
from oracle_control import ExactDisclosure
from paired_rollouts import grade_attempt
from rolloutengine.chat import ChatModel
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.harness.user_proxy import UserProxyProvider
from shellbox.context import ShellboxContext
from taskcompendium.models import TaskSpec
from taskcompendium.user_proxy import USER_PROXY_ACTION_INTERFACE


def cases(pilot: Path, mode: str) -> list[tuple[str, TaskSpec]]:
    if mode == "collect":
        return [
            (ex.audit["task_id"], ex.full_spec) for ex in load_pilot_examples(pilot, split="train", families=("ifeval",))
        ]
    complete = {}
    with (pilot / "calibrated_full_specs.jsonl").open() as f:
        for line in f:
            spec = TaskSpec.model_validate_json(line)
            complete[spec.id.removesuffix(":calibrated_full")] = spec
    output = []
    for ex in load_pilot_examples(pilot, families=("ifeval", "math_delivery")):
        task_id = ex.audit["task_id"]
        spec = complete[task_id]
        if spec.context != ex.full_spec.context or spec.grader != ex.full_spec.grader:
            raise ValueError(f"Unexpected calibration task {task_id}")
        output.append((task_id, spec))
    return output


async def run(args: argparse.Namespace) -> None:
    tasks = cases(args.pilot_dir, args.mode)
    # The first call decision precedes this reply. Hold it fixed for the entire full-spec control.
    backend = ExactDisclosure("The request is complete. Use the instructions already provided.")
    harness = ShellHarness(command_timeout=None, tools={USER_PROXY_ACTION_INTERFACE: UserProxyProvider(backend)})
    engine = RolloutEngine(ShellboxContext(), {"shell": harness})
    sem = asyncio.Semaphore(args.concurrency)
    async with AsyncOpenAI(base_url=args.base_url, api_key=args.api_key) as client:
        agent = ChatModel(client, args.model, max_tokens=2048, extra_body={"temperature": 0.0})

        async def one(task_id: str, task: TaskSpec) -> dict:
            async with sem:
                attempt = await grade_attempt(engine, task, agent)
            return dict(task_id=task_id, **asdict(attempt))

        rows = await asyncio.gather(*(one(k, task) for k, task in tasks))
    args.output_json.write_text(json.dumps(rows) + "\n")
    print(
        args.mode, len(rows), "asked", sum(bool(t["questions"]) for t in rows), "passed", sum(t["passed"] for t in rows)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["collect", "calibrate"])
    parser.add_argument("--pilot-dir", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="unused")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, default=24)
    asyncio.run(run(parser.parse_args()))
