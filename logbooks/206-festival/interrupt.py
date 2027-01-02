# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resume one read-only Snowball history against four concurrent shop events."""

import argparse
import asyncio
import json
import logging
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from marin.inference.config import ServedModelConfig
from marin.inference.serve import local_inference
from openai import AsyncOpenAI
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.models import Model, ModelRequest, ModelTurn

from experiments.post_training.festival.browser import desk_catalog
from experiments.post_training.office.desk_eval import CHIPS, CONTEXT, SERVER, attempt
from experiments.post_training.office.desk_replay import replay

from .api_transfer import POLICIES
from .desk_sample import MAX_ACTIVE, OPTIONS, fingerprint, seed_for
from .failure_modes import WRITES
from .resume import CUT, DRAWS, Case, Prefix, capture, history, snowball

CONDITIONS = ("control", "update", "conflict", "partial")
BATCH = 21


def panel(path: Path, digest: str):
    tasks = desk_catalog(path, digest)
    keys = sorted({key.split("-")[0] for key in tasks})
    assert len(keys) == 63 and len(tasks) == len(keys) * len(CONDITIONS)
    groups = {}
    for key in keys:
        cases = {}
        for cond in CONDITIONS:
            task = tasks[f"{key}-{cond}"]
            assert task.labels["split"] == "held" and task.labels["company"] == "2"
            system, opening, found, handoff, change = task.context.events
            initial = history(task, (system, opening, found, handoff))
            cases[cond] = Case(initial, task, change.content, "", "")
        assert all(c.initial.context == cases["control"].initial.context for c in cases.values())
        groups[key] = cases
    return groups


def eligible(prefix: Prefix):
    """Only branch at a still-active boundary before any mutation attempt."""
    return len(prefix.turns) == CUT and all(
        t.message.get("tool_calls") and not any(c["function"]["name"] in WRITES for c in t.message["tool_calls"])
        for t in prefix.turns
    )


async def continue_task(case: Case, prefix: Prefix, policy: Model):
    """Use the pre-event observations for historical calls and the new state for fresh ones."""
    assert eligible(prefix)
    index = 0
    boundary = None
    past = None

    async def interrupted(request: ModelRequest) -> ModelTurn:
        nonlocal index, boundary, past
        if index < CUT:
            index += 1
            return prefix.turns[index - 1]
        if boundary is None:
            # These read-only calls ran on the post-event snapshot to charge the original
            # turn budget. Their fresh replies must never reach the solver.
            original = iter(prefix.observations)
            past = tuple(next(original) if m["role"] == "tool" else m for m in request.messages)
            assert next(original, None) is None
            assert [m["tool_call_id"] for m in past if m["role"] == "tool"] == [
                m["tool_call_id"] for m in request.messages if m["role"] == "tool"
            ]
            boundary = len(past)
        update = {"role": "user", "content": case.correction}
        return await policy(replace(request, messages=(*past, update, *request.messages[boundary:])))

    result = await attempt(case.initial, interrupted)
    assert boundary is not None
    result["observations"][: len(prefix.observations)] = prefix.observations
    return result


async def sample(groups, endpoint):
    slots = asyncio.Semaphore(MAX_ACTIVE)
    async with AsyncOpenAI(base_url=endpoint.base_url, api_key="local", max_retries=0) as client:

        async def run(key, draw):
            cases = groups[key]
            seed = seed_for(key, draw)
            policy = snowball(client, endpoint.model, seed)
            async with slots:
                prefix = await capture(cases["control"], policy)
            if not eligible(prefix):
                return dict(
                    id=key,
                    draw=draw,
                    seed=seed,
                    arms={},
                    early_stop=not all(t.message.get("tool_calls") for t in prefix.turns),
                )

            async def branch(case):
                async with slots:
                    return await continue_task(case, prefix, policy)

            async with asyncio.TaskGroup() as batch:
                runs = {name: batch.create_task(branch(case)) for name, case in cases.items()}
            return dict(id=key, draw=draw, seed=seed, arms={k: j.result() for k, j in runs.items()})

        async with asyncio.TaskGroup() as batch:
            jobs = [batch.create_task(run(key, d)) for key in groups for d in range(DRAWS)]
        return [j.result() for j in jobs]


def evaluate(label, root, digest, weights):
    configure_coreweave_s3()
    assert fingerprint(weights) == POLICIES[label]
    dest = root / f"{label}.json"
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "cases.parquet"
        path.write_bytes((root / path.name).read_bytes())
        groups = panel(path, digest)
    config = ServedModelConfig(weights=str(weights), api_model="snowball", tensor_parallel_size=1, max_model_len=CONTEXT)
    rows = []
    with local_inference(config, SERVER, num_chips=CHIPS) as server:
        for start in range(0, len(groups), BATCH):
            part = {k: groups[k] for k in list(groups)[start : start + BATCH]}
            chunk = root / f"{label}-{digest}-{start}.part"
            if not chunk.exists():
                chunk.write_text(json.dumps(asyncio.run(sample(part, server.model.endpoint))))
            rows.extend(json.loads(chunk.read_bytes()))
            logging.info("Graded %d of %d matched groups", len(rows), len(groups) * DRAWS)
    dest.write_text(json.dumps(dict(rows=rows, archive=digest, policy=POLICIES[label], cut=CUT, sampling=OPTIONS)))


async def verify(groups, report, label, digest):
    assert report["policy"] == POLICIES[label] and report["archive"] == digest
    assert report["cut"] == CUT and report["sampling"] == OPTIONS
    pending = {(k, d) for k in groups for d in range(DRAWS)}
    stats = Counter()
    for row in report["rows"]:
        key, draw = row["id"], row["draw"]
        pending.remove((key, draw))
        assert row["seed"] == seed_for(key, draw)
        arms = row["arms"]
        if not arms:
            stats["early_stop" if row["early_stop"] else "early_mutation"] += 1
            continue
        stats["continued"] += 1
        assert set(arms) == set(CONDITIONS)
        first = arms["control"]["turns"][:CUT]
        assert all(t["calls"] and all(c["function"]["name"] not in WRITES for c in t["calls"]) for t in first)
        n = sum(len(t["calls"]) for t in first)
        for name in CONDITIONS:
            out = arms[name]
            assert len(out["turns"]) > CUT and out["turns"][:CUT] == first
            rebuilt = await replay(groups[key][name].initial, out)
            if name != "control":
                rebuilt["observations"][:n] = arms["control"]["observations"][:n]
            assert rebuilt == out
            stats[name] += int(out["reward"])
    assert not pending
    print(label, dict(stats))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("evaluate")
    run.add_argument("label", choices=POLICIES)
    run.add_argument("root", type=StoragePath)
    run.add_argument("digest")
    run.add_argument("weights", type=StoragePath)
    check = sub.add_parser("verify")
    check.add_argument("directory", type=Path)
    check.add_argument("digest")
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate(args.label, args.root, args.digest, args.weights)
    else:
        groups = panel(args.directory / "cases.parquet", args.digest)
        for label in POLICIES:
            report = json.loads((args.directory / f"{label}.json").read_bytes())
            asyncio.run(verify(groups, report, label, args.digest))
