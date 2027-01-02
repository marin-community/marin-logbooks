# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Branch a live two-turn Snowball trajectory around a fixed GLM coworker correction."""

import argparse
import asyncio
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from marin.inference.config import ServedModelConfig
from marin.inference.serve import local_inference
from marin.inference.types import OpenAIEndpoint
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat import ChatModel
from rolloutengine.models import Model, ModelRequest, ModelTurn
from taskcompendium.models import ConversationInput, TaskSpec, TextMessage

from experiments.post_training.festival.browser import desk_catalog
from experiments.post_training.festival.corpus import engine
from experiments.post_training.mismatch_probe.metrics import prompt_cluster_bootstrap
from experiments.post_training.office.desk_eval import CHIPS, COMPLETION, CONTEXT, SERVER, attempt, episode
from experiments.post_training.office.desk_replay import replay

from .api_transfer import POLICIES
from .desk_sample import MAX_ACTIVE, OPTIONS, fingerprint, seed_for

CUT = 2
DRAWS = 2
BATCH = 30
ARMS = ("early", "resume", "omit")
FIELDS = ("reasoning", "reasoning_content")


@dataclass(frozen=True)
class Case:
    initial: TaskSpec
    early: TaskSpec
    correction: str
    mistaken: str
    intended: str


def history(task: TaskSpec, events: tuple[TextMessage, ...]) -> TaskSpec:
    context = ConversationInput(events=events)
    revision = sha256(context.model_dump_json().encode()).hexdigest()
    return task.model_copy(update={"context": context, "source": task.source.model_copy(update={"revision": revision})})


def case_for(task: TaskSpec) -> Case:
    """Select only the main conversation from the frozen multi-speaker task."""
    events = tuple(e for e in task.context.events if isinstance(e, TextMessage))
    system, opening, *middle, handoff = events
    assert len(events) == 9 and system.role == "system"
    numbers = [(e, re.findall(r"\b\d{6}\b", e.content)) for e in middle]
    authors = Counter(e.content.split(": ", 1)[0] for e, ids in numbers if ids)
    assert sorted(authors.values()) == [1, 2]
    (wrong, [stale]), (fix, [correct]) = [
        (e, ids) for e, ids in numbers if ids and authors[e.content.split(": ", 1)[0]] == 2
    ]
    assert stale != correct
    prefix = (system, opening, wrong, handoff)
    return Case(history(task, prefix), history(task, (*prefix, fix)), fix.content, stale, correct)


def without_reasoning(turn: ModelTurn) -> ModelTurn:
    return replace(
        turn,
        message={k: v for k, v in turn.message.items() if k not in FIELDS},
        metadata={k: v for k, v in turn.metadata.items() if k not in FIELDS},
    )


@dataclass(frozen=True)
class Prefix:
    turns: tuple[ModelTurn, ...]
    observations: tuple[dict, ...]


async def capture(case: Case, model: Model) -> Prefix:
    """Run only the initial request and keep native model history in process memory."""
    spec = episode(case.initial)
    limits = spec.limits.model_copy(update={"max_turns": CUT})
    result = await engine().run_task(spec.model_copy(update={"limits": limits}), model)
    if result.rollout.failure:
        raise RuntimeError((case.initial.id, result.rollout.stop_reason))
    (conversation,) = result.rollout.conversations
    return Prefix(
        tuple(step.turn for step in conversation.steps),
        tuple(msg for step in conversation.steps for msg in step.transition.observations),
    )


async def resume(case: Case, prefix: Prefix, model: Model) -> dict:
    """Rebuild state with the original tools, then insert the new user message exactly once."""
    turn = 0
    boundary = None

    async def continue_from(request: ModelRequest) -> ModelTurn:
        nonlocal turn, boundary
        if turn < len(prefix.turns):
            turn += 1
            return prefix.turns[turn - 1]
        messages = request.messages
        if boundary is None:
            assert turn == CUT
            assert tuple(m for m in messages if m["role"] == "tool") == prefix.observations
            boundary = len(messages)
        update = {"role": "user", "content": case.correction}
        turn += 1
        return await model(replace(request, messages=(*messages[:boundary], update, *messages[boundary:])))

    result = await attempt(case.initial, continue_from)
    assert tuple(result["observations"][: len(prefix.observations)]) == prefix.observations
    return result


def snowball(client: AsyncOpenAI, name: str, seed: int) -> Model:
    async def policy(request: ModelRequest) -> ModelTurn:
        turn = sum(m["role"] == "assistant" for m in request.messages)
        response = await ChatModel(client, name, COMPLETION, dict(OPTIONS, seed=seed + turn), CONTEXT)(request)
        if reasoning := response.metadata.get("reasoning"):
            return replace(response, message={**response.message, "reasoning": reasoning})
        return response

    return policy


async def sample(tasks: list[TaskSpec], endpoint: OpenAIEndpoint) -> list[dict]:
    slots = asyncio.Semaphore(MAX_ACTIVE)
    async with AsyncOpenAI(base_url=endpoint.base_url, api_key="local", max_retries=0) as client:

        async def run(task: TaskSpec, draw: int) -> dict:
            case = case_for(task)
            seed = seed_for(task.id, draw)
            model = snowball(client, endpoint.model, seed)
            async with slots:
                prefix = await capture(case, model)
            stripped = replace(prefix, turns=tuple(without_reasoning(t) for t in prefix.turns))

            async def branch(arm: str) -> dict:
                async with slots:
                    if arm == "early":
                        return await attempt(case.early, model)
                    return await resume(case, prefix if arm == "resume" else stripped, model)

            async with asyncio.TaskGroup() as branches:
                runs = {arm: branches.create_task(branch(arm)) for arm in ARMS}
            # Reports contain tool evidence and usage only, never stored assistant thoughts.
            return dict(
                id=task.id,
                draw=draw,
                seed=seed,
                prefix=len(prefix.turns),
                retained=sum(any(t.message.get(k) for k in FIELDS) for t in prefix.turns),
                arms={arm: job.result() for arm, job in runs.items()},
            )

        async with asyncio.TaskGroup() as group:
            jobs = [group.create_task(run(t, draw)) for draw in range(DRAWS) for t in tasks]
        return [job.result() for job in jobs]


def evaluate(label: str, root: StoragePath, archive: StoragePath, digest: str, weights: StoragePath):
    configure_coreweave_s3()
    identity = fingerprint(weights)
    if identity != POLICIES[label]:
        raise ValueError("Unexpected checkpoint")
    with TemporaryDirectory() as folder:
        path = Path(folder) / "shop2.parquet"
        path.write_bytes(archive.read_bytes())
        tasks = list(desk_catalog(path, digest).values())
    assert len(tasks) == 120 and all(t.labels["split"] == "held" and t.labels["company"] == "2" for t in tasks)
    output = root / f"{label}.json"
    if output.exists():
        raise FileExistsError(output)
    config = ServedModelConfig(weights=str(weights), api_model="snowball", tensor_parallel_size=1, max_model_len=CONTEXT)
    rows = []
    with local_inference(config, SERVER, num_chips=CHIPS) as server:
        for start in range(0, len(tasks), BATCH):
            part = tasks[start : start + BATCH]
            chunk = root / f"{label}-{digest}-{start}.part"
            if not chunk.exists():
                chunk.write_text(json.dumps(asyncio.run(sample(part, server.model.endpoint))))
            saved = json.loads(chunk.read_bytes())
            assert len(saved) == len(part) * DRAWS
            rows.extend(saved)
            logging.info("Graded %d of %d matched triples", len(rows), len(tasks) * DRAWS)
    output.write_text(json.dumps(dict(rows=rows, archive=digest, policy=identity, cut=CUT, sampling=OPTIONS)))


async def verify(tasks: dict[str, TaskSpec], report: dict, label: str, digest: str):
    assert report["archive"] == digest and report["policy"] == POLICIES[label]
    assert report["sampling"] == OPTIONS and report["cut"] == CUT
    expected = {(key, n) for key in tasks for n in range(DRAWS)}
    scores = {arm: Counter() for arm in ARMS}
    gaps = []
    lengths = Counter()
    for row in report["rows"]:
        key, draw = row["id"], row["draw"]
        expected.remove((key, draw))
        case = case_for(tasks[key])
        arms = row["arms"]
        assert row["seed"] == seed_for(key, draw) and set(arms) == set(ARMS)
        for arm, result in arms.items():
            assert await replay(case.early if arm == "early" else case.initial, result) == result
            scores[arm][key] += int(result["reward"])
        full, omit = arms["resume"]["turns"], arms["omit"]["turns"]
        assert full[:CUT] == omit[:CUT] and min(len(full), CUT) == row["prefix"]
        assert (len(full) > CUT) == (len(omit) > CUT)
        lengths[row["retained"]] += 1
        if len(full) > CUT:
            gaps.append(full[CUT]["usage"]["prompt_tokens"] - omit[CUT]["usage"]["prompt_tokens"])
    assert not expected
    print(label, "retained turns", lengths, "continued", len(gaps), "longer", sum(x > 0 for x in gaps), median(gaps))
    for arm in ARMS:
        print(label, arm, sum(scores[arm].values()), "coverage", sum(n > 0 for n in scores[arm].values()))
    keys = sorted(tasks)
    groups = [tasks[k].labels["family"] for k in keys]
    for a, b in (("early", "resume"), ("omit", "resume")):
        delta = [scores[b][k] - scores[a][k] for k in keys]

        def change(indices, delta=delta):
            return {"difference": sum(delta[i] for i in indices) / (DRAWS * len(indices))}

        estimate = prompt_cluster_bootstrap(groups, change, seed=206, draws=20000)
        print(label, b, "minus", a, estimate.point, estimate.intervals)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("evaluate")
    run.add_argument("label", choices=POLICIES)
    for field in ("root", "archive", "digest", "weights"):
        run.add_argument(field)
    check = commands.add_parser("verify")
    check.add_argument("directory", type=Path)
    check.add_argument("digest")
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate(args.label, StoragePath(args.root), StoragePath(args.archive), args.digest, StoragePath(args.weights))
    else:
        tasks = desk_catalog(args.directory / "shop2.parquet", args.digest)
        for label in POLICIES:
            report = json.loads((args.directory / f"{label}.json").read_bytes())
            asyncio.run(verify(tasks, report, label, args.digest))
