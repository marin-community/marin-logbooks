# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One greedy attempt per private desk task with the public Snowball release."""

import argparse
import asyncio
import json
import logging
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from marin.inference.config import ServedModelConfig, VllmEngineConfig, VllmLauncherType, VllmSource
from marin.inference.serve import local_inference
from marin.inference.types import OpenAIEndpoint
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat import ChatModel
from rolloutengine.models import Model, TraceMode
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import TaskSpec

from experiments.post_training.festival.browser import (
    BRIEF_DIGEST,
    DESK_PAIRS,
    REVIEWED_DIGEST,
    desk_catalog,
    desk_digest,
)
from experiments.post_training.festival.corpus import engine, rollout

MODEL = "open-athena/Marin-Snowball-67B-A2B-v0.25"
REVISION = "2f41ab13f4180c9c96819c95b4fb222aa2d84e31"
MOCHI = "Big Mochi RL step 200"
MOCHI_INDEX = "833a7e924cb8b43880b0a3d0fd77865a7b4ce2cd88a380dcd00239039e38603a"
CONTEXT = 131072
COMPLETION = 8192
SAMPLING = {
    "temperature": 0,
    "stop_token_ids": [128001, 128008, 128009],
    "chat_template_kwargs": {"enable_thinking": True},
}
CHIPS = 4
SERVER = VllmEngineConfig(
    launcher=VllmLauncherType.CUDA,
    source=VllmSource.MARIN_FORK,
    max_num_seqs=32,
    max_num_batched_tokens=7168,
    extra_args=(
        "--data-parallel-size",
        str(CHIPS),
        "--enable-expert-parallel",
        "--reasoning-parser",
        "grug",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--generation-config",
        "vllm",
    ),
)


def episode(task: TaskSpec):
    spec = rollout(task, TraceMode.MESSAGES)
    # Charge repeated prefixes separately from the context window for one model call.
    limits = spec.limits.model_copy(update=dict(max_total_tokens=524288, model_turn_timeout=480, attempt_timeout=1800))
    return spec.model_copy(update=dict(limits=limits))


async def attempt(task: TaskSpec, policy: Model) -> dict:
    """Retain replayable actions, token usage and observations without reasoning text."""
    result = await engine().run_task(episode(task), policy)
    if result.rollout.failure or result.grade.status != Outcome.GRADED or result.grade.reward is None:
        raise RuntimeError((task.id, result.rollout.stop_reason, result.grade.status, result.rollout.failure))
    (conversation,) = result.rollout.conversations
    turns = []
    for step in conversation.steps:
        turn = step.turn
        assert turn.usage is not None
        turns.append(dict(calls=turn.message.get("tool_calls", []), stop=turn.stop_reason, usage=asdict(turn.usage)))
    # A call at the turn limit executes even though the model never sees its response.
    observations = [msg for step in conversation.steps for msg in step.transition.observations]
    return dict(
        id=task.id,
        digest=canonical_sha256(task.model_dump(mode="json")),
        reward=result.grade.reward,
        stop=result.rollout.stop_reason,
        turns=turns,
        observations=observations,
    )


async def evaluate(tasks: list[TaskSpec], base_url: str, model: str):
    async with AsyncOpenAI(base_url=base_url, api_key="local", max_retries=0) as client:
        policy = ChatModel(client, model, COMPLETION, SAMPLING, CONTEXT)
        async with asyncio.TaskGroup() as batch:
            runs = [batch.create_task(attempt(task, policy)) for task in tasks]
        return [run.result() for run in runs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, required=True)
    parser.add_argument("--control", type=StoragePath)
    parser.add_argument("--control-output", type=StoragePath)
    parser.add_argument("--brief", type=StoragePath, nargs=2, metavar=("ARCHIVE", "OUTPUT"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    if bool(args.control) != bool(args.control_output) or args.output == args.control_output:
        parser.error("Supply both control paths and use distinct output paths")
    inputs = [(args.control, args.control_output)] if args.control else []
    if args.brief:
        if not args.control or args.brief[1] in (args.output, args.control_output):
            parser.error("Brief descriptions require a control and a distinct output")
        inputs.append(tuple(args.brief))
    inputs.append((args.archive, args.output))
    runs = []
    with TemporaryDirectory() as folder:
        path = Path(folder) / "tasks.parquet"
        for archive, dest in inputs:
            if dest.exists():
                raise FileExistsError(dest)
            path.write_bytes(archive.read_bytes())
            digest = desk_digest(path)
            runs.append((digest, list(desk_catalog(path, digest).values()), dest))
    if args.control and DESK_PAIRS.get(runs[0][0]) != runs[-1][0]:
        raise ValueError("Expected original control and guided treatment")
    if args.brief and (runs[0][0], runs[1][0]) != (REVIEWED_DIGEST, BRIEF_DIGEST):
        raise ValueError("Expected the reviewed control and brief descriptions")
    config = ServedModelConfig(
        weights=MODEL, revision=REVISION, api_model="snowball", tensor_parallel_size=1, max_model_len=CONTEXT
    )
    with local_inference(config, SERVER, num_chips=CHIPS) as session:
        endpoint = session.model.endpoint
        for digest, tasks, dest in runs:
            run_panel(tasks, endpoint, digest, dest, MODEL, REVISION)


def run_panel(
    tasks: list[TaskSpec], endpoint: OpenAIEndpoint, digest: str, dest: StoragePath, model: str, revision: str
):
    """Run one frozen panel and save the replay inputs under its checkpoint identity."""
    rows = asyncio.run(evaluate(tasks, endpoint.base_url, endpoint.model))
    report = dict(
        model=model,
        revision=revision,
        archive=digest,
        sampling=SAMPLING,
        context=CONTEXT,
        completion=COMPLETION,
        limits=episode(tasks[0]).limits.model_dump(),
        rows=rows,
    )
    dest.write_text(json.dumps(report, sort_keys=True))
    logging.info("Saved %d graded attempts for %s", len(rows), digest)


if __name__ == "__main__":
    main()
