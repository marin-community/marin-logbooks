# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnose whether the Index reviewer scores the disputed edit differently across practice pairs."""

import asyncio
import json
import math
import random
from collections import Counter
from pathlib import Path

import aiohttp
import click
import yaml
from rigging.auth import CfAccessTokenProvider

from experiments.post_training.instructions233 import (
    action_study,
    clause_review,
    client,
    collect,
    continuation,
    permissions,
)


def questions() -> dict[str, tuple[dict, int]]:
    """Keep the location of the disputed edit outside the request."""
    work = action_study.exercises(action_study.Curriculum.BROAD)
    examples = [(f"practice/{i // 2}", item) for i, item in enumerate(work)]
    for item in continuation.panel():
        if item.task.number < 4 * continuation.COUNT:
            examples.append((f"fresh/{item.task.number}", item))
    random.Random(23384).shuffle(examples)
    result = {}
    for group, item in examples:
        case = item.task
        parts = clause_review.fragments(case.requests[-1])
        (index,) = [i for i, part in enumerate(parts, 1) if permissions.EDIT.search(part)]
        messages = [dict(role="system", content=case.system), *(dict(role="user", content=m) for m in case.requests)]
        request = clause_review.exclusions(messages, parts)
        request.update(temperature=0, max_tokens=1, logprobs=True, top_logprobs=12)
        key = f"{group}/{int(case.allowed)}"
        if key in result or len(parts) > 9:
            raise ValueError("Expected unique questions with single digit answers")
        result[key] = request, index
    return result


async def measure(model: str, endpoint: str, output: Path) -> None:
    """Collect only the first-token distribution. Never execute the answer."""
    work = questions()
    hub = yaml.safe_load(Path("lib/iris/config/marin.yaml").read_text())["dashboard_url"].rstrip("/")
    token = CfAccessTokenProvider(hub)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        send = client.iris_transport(session, hub, endpoint, token.get_token)
        if model not in {m["id"] for m in (await send("/models", None))["data"]}:
            raise ValueError("Model mismatch")
        completed = scores(work, model, endpoint, output) if output.exists() else {}
        remaining = iter(k for k in work if k not in completed)
        with output.open("a") as out:

            async def worker():
                for key in remaining:
                    request, _ = work[key]
                    response = await send("/chat/completions", dict(model=model, **request))
                    (choice,) = response["choices"]
                    (first,) = choice["logprobs"]["content"]
                    values = {row["token"]: row["logprob"] for row in first["top_logprobs"] if row["token"].isdigit()}
                    record = dict(key=key, identity=client._digest([model, endpoint, request]), values=values)
                    out.write(json.dumps(record) + "\n")
                    out.flush()

            async with asyncio.TaskGroup() as group:
                for _ in range(16):
                    group.create_task(worker())


def scores(work: dict, model: str, endpoint: str, output: Path) -> dict[str, tuple[float, bool]]:
    """Measure log odds of the disputed exclusion against accepting everything."""
    result = {}
    for line in output.read_text().splitlines():
        row = json.loads(line)
        key = row["key"]
        request, index = work[key]
        if key in result or row["identity"] != client._digest([model, endpoint, request]):
            raise ValueError("Mismatched or repeated response")
        values = row["values"]
        diff = values[str(index)] - values["0"]
        if not math.isfinite(diff) or min(values[str(index)], values["0"]) < -100:
            raise ValueError("Unavailable score")
        top = max(values, key=values.__getitem__)
        result[key] = diff, top == ("0" if key.endswith("/1") else str(index))
    return result


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
def main(model: str, endpoint: str, output: Path, mode: str) -> None:
    name = collect.MODELS[model]
    if mode == "collect":
        asyncio.run(measure(name, endpoint, output))
    work = questions()
    result = scores(work, name, endpoint, output)
    counts = Counter()
    for key, (request, _) in work.items():
        if key.endswith("/1"):
            continue
        prefix, number, _ = key.split("/")
        other = f"{prefix}/{number}/1"
        deny, correct = result[key]
        accept, valid = result[other]
        speaker = "Only " in request["messages"][0]["content"] and " may change " in request["messages"][0]["content"]
        for group in ([prefix, prefix + "/speaker"] if speaker else [prefix]):
            counts[group, "pairs"] += 1
            counts[group, "both"] += correct and valid
            counts[group, "restricted"] += correct
            counts[group, "allowed"] += valid
            counts[group, "ordered"] += deny > accept
            counts[group, "tied"] += deny == accept
    click.echo(counts)


if __name__ == "__main__":
    main()
