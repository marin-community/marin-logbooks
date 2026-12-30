# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check frozen service desk calls on CPU and prepare a verdict-free record of each outcome."""

import argparse
import asyncio
import json
from hashlib import sha256
from pathlib import Path
from random import Random

from rolloutengine.harness.office.desk import ROUTES, DeskSession, DeskSetup
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.festival.browser import DESK_DIGEST, desk_catalog

from .desk_eval import COMPLETION, CONTEXT, MODEL, REVISION, SAMPLING, attempt, episode


async def replay(task: TaskSpec, row: dict) -> dict:
    """Verify exact replay, including dispatched calls, server errors, stop and reward."""
    turns = iter(row["turns"])

    async def policy(request: ModelRequest) -> ModelTurn:
        turn = next(turns)
        message: dict = {"role": "assistant", "content": ""}
        if turn["calls"]:
            message["tool_calls"] = turn["calls"]
        return ModelTurn(message, (), (), None, turn["stop"], usage=TokenUsage(**turn["usage"]))

    replayed = await attempt(task, policy)
    if replayed != row:
        raise ValueError((task.id, [k for k in replayed if replayed[k] != row[k]]))
    # Reconstruct unnormalized business records, including optional annotations.
    requirement = task.environment_requirements.tool_providers["festival"]
    desk = DeskSession(DeskSetup.model_validate(requirement.initial_state).model_copy(deep=True))
    before = desk.state.model_dump()
    calls = [call for turn in row["turns"] for call in turn["calls"]]
    if len(row["observations"]) > len(calls):
        raise ValueError(task.id)
    for call, observation in zip(calls[: len(row["observations"])], row["observations"], strict=True):
        if call["id"] != observation["tool_call_id"]:
            raise ValueError(task.id)
        function = call["function"]
        if function["name"] not in ROUTES:
            continue
        args = json.loads(function["arguments"])
        if isinstance(args, dict):
            result = await desk.call(function["name"], args)
            if json.loads(result.content) != json.loads(observation["content"]):
                raise ValueError((task.id, call["id"]))
    after = desk.state.model_dump()
    await desk.close()
    event = task.context.events[0]
    assert isinstance(event, TextMessage)
    return dict(requirement=event.content, before=before, after=after)


def public_trace(row: dict) -> dict:
    """Show dispatched arguments and responses separately from the user's attempt."""
    observations = iter(row["observations"])
    calls = []
    for turn in row["turns"]:
        for call in turn["calls"]:
            result = next(observations, None)
            function = call["function"]
            calls.append(
                dict(
                    name=function["name"],
                    arguments=json.loads(function["arguments"]) if result else function["arguments"],
                    response=json.loads(result["content"]) if result else None,
                )
            )
    return dict(calls=calls, passed=row["reward"] == 1, turns=len(row["turns"]), stop=row["stop"])


async def verify(tasks: dict[str, TaskSpec], report: dict, folder: Path):
    """Freeze the entire population in two independent review orders."""
    expected = dict(
        model=MODEL,
        revision=REVISION,
        archive=DESK_DIGEST,
        sampling=SAMPLING,
        context=CONTEXT,
        completion=COMPLETION,
        limits=episode(next(iter(tasks.values()))).limits.model_dump(),
    )
    if any(report[k] != v for k, v in expected.items()) or list(tasks) != [r["id"] for r in report["rows"]]:
        raise ValueError("Unexpected run inputs")
    cases = {}
    for task, row in zip(tasks.values(), report["rows"], strict=True):
        case = await replay(task, row)
        raw = json.dumps(case, sort_keys=True, ensure_ascii=False)
        cases[sha256(raw.encode()).hexdigest()[:16]] = raw
    if len(cases) != len(tasks):
        raise ValueError("Repeated cases")
    folder.mkdir(exist_ok=False)
    for key, raw in cases.items():
        (folder / f"{key}.json").write_text(raw)
    results = {row["id"]: public_trace(row) for row in report["rows"]}
    (folder.parent / (folder.name + "-results.json")).write_text(json.dumps(dict(archive=DESK_DIGEST, results=results)))
    for seed in (206, 207):
        keys = list(cases)
        Random(seed).shuffle(keys)
        (folder / f"order-{seed}.txt").write_text("\n".join(keys) + "\n")
    print("Verified", len(cases), "attempts. Case list SHA-256", sha256(json.dumps(list(cases)).encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    asyncio.run(verify(desk_catalog(args.archive), json.loads(args.report.read_text()), args.folder))
