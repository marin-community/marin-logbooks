# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check frozen service desk calls on CPU and prepare a verdict-free record of each outcome."""

import argparse
import asyncio
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

from rolloutengine.harness.office.desk import ROUTES, DeskSession, DeskSetup
from rolloutengine.models import ModelRequest, ModelTurn, TokenUsage
from taskcompendium.models import TaskSpec, TextMessage

from experiments.post_training.festival.browser import FRESH_RELEASES, desk_catalog, desk_digest

from .desk_eval import COMPLETION, CONTEXT, MOCHI, MOCHI_INDEX, MODEL, REVISION, SAMPLING, attempt, episode

ORIGINAL_DIGEST = "6fc8d8688f8f6af4598ab105dd6a63ab4341bdac0eea508cdc1835d3fdf6dd75"


async def replay(task: TaskSpec, row: dict) -> dict:
    """Reissue a frozen sequence of model actions and charge its original token usage."""
    turns = iter(row["turns"])

    async def policy(request: ModelRequest) -> ModelTurn:
        turn = next(turns)
        message: dict = {"role": "assistant", "content": ""}
        if turn["calls"]:
            message["tool_calls"] = turn["calls"]
        return ModelTurn(message, (), (), None, turn["stop"], usage=TokenUsage(**turn["usage"]))

    return await attempt(task, policy)


async def records(task: TaskSpec, row: dict) -> dict:
    """Reconstruct unnormalized business records, including optional annotations."""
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


async def verify(
    tasks: dict[str, TaskSpec],
    report: dict,
    folder: Path,
    digest: str,
    original_path: Path | None = None,
    snowball: Path | None = None,
):
    """Freeze the entire population in two independent review orders."""
    original = None
    source_digest = digest
    if original_path:
        source_digest = sha256(original_path.read_bytes()).hexdigest()
        if source_digest != ORIGINAL_DIGEST:
            source_digest = desk_digest(original_path)
        original = desk_catalog(original_path, source_digest)
    mochi = report["model"] == MOCHI
    if mochi and (digest not in FRESH_RELEASES or source_digest not in FRESH_RELEASES):
        raise ValueError("Big Mochi requires a fresh desk panel")
    expected = dict(
        model=MOCHI if mochi else MODEL,
        revision=MOCHI_INDEX if mochi else REVISION,
        archive=source_digest,
        sampling=SAMPLING,
        context=CONTEXT,
        completion=COMPLETION,
        limits=episode(next(iter(tasks.values()))).limits.model_dump(),
    )
    if any(report[k] != v for k, v in expected.items()) or list(tasks) != [r["id"] for r in report["rows"]]:
        raise ValueError("Unexpected run inputs")
    baseline = {}
    if snowball:
        if not mochi:
            raise ValueError("Supply the Snowball comparison only with the Big Mochi report")
        control = json.loads(snowball.read_text())
        for key, value in dict(expected, model=MODEL, revision=REVISION).items():
            if control[key] != value:
                raise ValueError(f"Different Snowball setting {key}")
        if list(tasks) != [r["id"] for r in control["rows"]]:
            raise ValueError("Unmatched Snowball requests")
        baseline = {r["id"]: r for r in control["rows"]}
    pairs: Counter[tuple[bool, bool]] = Counter()
    cases = {}
    results = {}

    async def verified_attempt(task: TaskSpec, row: dict) -> dict:
        source = original[task.id] if original else task
        frozen = await replay(source, row)
        observed = frozen["observations"]
        if source_digest == ORIGINAL_DIGEST and row["stop"] == "max_turns":
            # The v1.1 report retained only responses seen by the next model call.
            observed = observed[: len(observed) - len(row["turns"][-1]["calls"])]
        if dict(frozen, observations=observed) != row:
            raise ValueError(("Original run failed to reproduce", task.id))
        scored = frozen
        if original:
            if source.context != task.context or source.interaction_tools != task.interaction_tools:
                raise ValueError(("Changed model inputs", task.id))
            scored = await replay(task, row)
            if dict(scored, digest=frozen["digest"], reward=frozen["reward"]) != frozen:
                raise ValueError(("Changed trajectory", task.id))
        return scored

    for task, row in zip(tasks.values(), report["rows"], strict=True):
        scored = await verified_attempt(task, row)
        results[task.id] = dict(public_trace(scored), original_passed=row["reward"] == 1)
        if mochi:
            results[task.id]["model"] = MOCHI
        if baseline:
            other = baseline[task.id]
            if other["digest"] != row["digest"]:
                raise ValueError(("Snowball comparison failed to reproduce", task.id))
            control_attempt = await verified_attempt(task, other)
            results[task.id]["snowball"] = dict(public_trace(control_attempt), original_passed=other["reward"] == 1)
            pairs[control_attempt["reward"] == 1, scored["reward"] == 1] += 1
        case = await records(task, scored)
        raw = json.dumps(case, sort_keys=True, ensure_ascii=False)
        cases[sha256(raw.encode()).hexdigest()[:16]] = raw
    if len(cases) != len(tasks):
        raise ValueError("Repeated cases")
    folder.mkdir(exist_ok=False)
    for key, raw in cases.items():
        (folder / f"{key}.json").write_text(raw)
    (folder.parent / (folder.name + "-results.json")).write_text(
        json.dumps(dict(archive=digest, model=report["model"], revision=report["revision"], results=results))
    )
    for seed in (206, 207):
        keys = list(cases)
        Random(seed).shuffle(keys)
        (folder / f"order-{seed}.txt").write_text("\n".join(keys) + "\n")
    print("Verified", len(cases), "attempts. Case list SHA-256", sha256(json.dumps(list(cases)).encode()).hexdigest())
    if pairs:
        print(
            "Both",
            pairs[True, True],
            "Snowball only",
            pairs[True, False],
            "Mochi only",
            pairs[False, True],
            "Neither",
            pairs[False, False],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--original", type=Path, help="Reproduce a frozen run before rescoring on the current release")
    parser.add_argument("--snowball", type=Path, help="Pair Big Mochi with a frozen Snowball report on identical tasks")
    args = parser.parse_args()
    digest = desk_digest(args.archive)
    asyncio.run(
        verify(
            desk_catalog(args.archive, digest),
            json.loads(args.report.read_text()),
            args.folder,
            digest,
            args.original,
            args.snowball,
        )
    )
