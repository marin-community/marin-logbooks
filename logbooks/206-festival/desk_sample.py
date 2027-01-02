# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Matched seeded attempts on the fixed desk panel, one frozen policy per job."""

import argparse
import asyncio
import json
import logging
from dataclasses import dataclass, replace
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from marin.inference.config import ServedModelConfig
from marin.inference.serve import local_inference
from marin.inference.types import OpenAIEndpoint
from openai import AsyncOpenAI
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat import ChatModel
from rolloutengine.models import ModelRequest, ModelTurn
from taskcompendium.models import TaskSpec

from experiments.post_training.festival.browser import ATOMIC_DIGEST, desk_catalog
from experiments.post_training.office.desk_eval import CHIPS, COMPLETION, CONTEXT, SAMPLING, SERVER, attempt, episode

DRAWS = 8
MAX_ACTIVE = 80
OPTIONS = dict(SAMPLING, temperature=0.7)
CHECKPOINTS = {
    "release": "e1ce75e65eb603e9454760a14df786ea10d49fa9b8e4f210cf6fb69ee5698f69",
    "step8": "a72c13b35ea558a34170773983eaee98c104ed403cc51252f236722b55775482",
}


@dataclass(frozen=True)
class Panel:
    archive: str
    checkpoint: str
    draws: int


def pilot(label: str) -> Panel:
    return Panel(ATOMIC_DIGEST, CHECKPOINTS[label], DRAWS)


class History(StrEnum):
    MESSAGES = "messages"
    INTERLEAVED = "interleaved"


def fingerprint(weights: StoragePath) -> str:
    """Distinguish the checkpoints even when their shard indexes have identical layouts."""
    index = (weights / "model.safetensors.index.json").read_bytes()
    names = sorted(set(json.loads(index)["weight_map"].values()))
    digest = sha256(index)
    fs, path = filesystem_for(str(weights))
    for name in names[::9]:
        digest.update(fs.cat_file(f"{path}/{name}", start=0, end=2**20))
    return digest.hexdigest()


def seed_for(task_id: str, draw: int) -> int:
    """Reserve a block of seeds per episode so turns use different random numbers."""
    value = sha256(f"206/{task_id}/{draw}".encode()).digest()
    return int.from_bytes(value[:6], "big") * 256


async def sample(tasks: list[TaskSpec], endpoint: OpenAIEndpoint, history: History, draws: int) -> list[dict]:
    slots = asyncio.Semaphore(MAX_ACTIVE)
    completed = 0
    async with AsyncOpenAI(base_url=endpoint.base_url, api_key="local", max_retries=0) as client:

        async def run(task: TaskSpec, draw: int) -> dict:
            nonlocal completed
            seed = seed_for(task.id, draw)
            turn = 0

            async def policy(request: ModelRequest) -> ModelTurn:
                nonlocal turn
                model = ChatModel(client, endpoint.model, COMPLETION, dict(OPTIONS, seed=seed + turn), CONTEXT)
                turn += 1
                response = await model(request)
                # vLLM reads reasoning from the assistant message on the next request.
                if history == History.INTERLEAVED and (reasoning := response.metadata.get("reasoning")):
                    return replace(response, message={**response.message, "reasoning": reasoning})
                return response

            async with slots:
                result = await attempt(task, policy)
                completed += 1
                if completed % len(tasks) == 0:
                    logging.info("Graded %d of %d attempts", completed, draws * len(tasks))
                return dict(draw=draw, seed=seed, result=result)

        async with asyncio.TaskGroup() as group:
            runs = [group.create_task(run(task, draw)) for draw in range(draws) for task in tasks]
        return [run.result() for run in runs]


def score(
    label: str,
    archive: StoragePath,
    weights: StoragePath,
    output: StoragePath,
    history: History,
    panel: Panel,
    *,
    chunk_size: int | None = None,
) -> None:
    """Grade every task with fresh state on each draw, saving actions for private CPU replay."""
    configure_coreweave_s3()
    if output.exists():
        raise FileExistsError(output)
    identity = fingerprint(weights)
    if identity != panel.checkpoint:
        raise ValueError(f"Unexpected checkpoint for {label}")
    config = ServedModelConfig(weights=str(weights), api_model="snowball", tensor_parallel_size=1, max_model_len=CONTEXT)
    with local_inference(config, SERVER, num_chips=CHIPS) as session:
        score_in_session(label, archive, output, history, panel, session.model.endpoint, chunk_size)


def score_in_session(
    label: str,
    archive: StoragePath,
    output: StoragePath,
    history: History,
    panel: Panel,
    endpoint: OpenAIEndpoint,
    chunk_size: int | None,
) -> None:
    """Run one panel through a model endpoint with a previously verified checkpoint."""
    with TemporaryDirectory() as folder:
        path = Path(folder) / "tasks.parquet"
        path.write_bytes(archive.read_bytes())
        tasks = list(desk_catalog(path, panel.archive).values())
    rows = []
    if chunk_size is None:
        rows = asyncio.run(sample(tasks, endpoint, history, panel.draws))
    else:
        # Keep completed, independently seeded groups through scheduler preemptions.
        for start in range(0, len(tasks), chunk_size):
            part = tasks[start : start + chunk_size]
            key = sha256(str((panel, history, OPTIONS, [t.id for t in part])).encode()).hexdigest()
            path = StoragePath(f"{output}.{key}.part")
            if not path.exists():
                block = asyncio.run(sample(part, endpoint, history, panel.draws))
                path.write_text(json.dumps(block))
            block = json.loads(path.read_text())
            assert len(block) == len(part) * panel.draws
            rows.extend(block)
            logging.info("Graded %d of %d attempts for %s", len(rows), len(tasks) * panel.draws, label)
        order = {task.id: i for i, task in enumerate(tasks)}
        rows.sort(key=lambda row: (row["draw"], order[row["result"]["id"]]))
    report = dict(
        history=history,
        fingerprint=panel.checkpoint,
        archive=panel.archive,
        sampling=OPTIONS,
        context=CONTEXT,
        completion=COMPLETION,
        limits=episode(tasks[0]).limits.model_dump(mode="json"),
        rows=rows,
    )
    output.write_text(json.dumps(report, sort_keys=True))
    logging.info("Saved %d graded attempts for %s", len(rows), label)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=CHECKPOINTS)
    for field in ("archive", "weights", "output"):
        parser.add_argument(field, type=StoragePath)
    parser.add_argument("--history", type=History, choices=list(History), default=History.INTERLEAVED)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    score(args.label, args.archive, args.weights, args.output, args.history, pilot(args.label))
