# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Distill paired demonstrations only when both final answers match the independent renderer."""

import asyncio
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import aiohttp
import click
import yaml
from rigging.auth import CfAccessTokenProvider

from experiments.post_training.instructions233 import client, collect, workshop

SEED = 23331
PAIRS = 1536
BUDGET = client.Budget(2048, 4096, 6144)
MODEL = collect.MODELS["qwen"]
BINDING = client.Binding(MODEL, MODEL.split("@")[1])


async def generate(tasks: list[client.Task], endpoint: str, path: Path) -> dict:
    hub = yaml.safe_load(Path("lib/iris/config/marin.yaml").read_text())["dashboard_url"].rstrip("/")
    auth = CfAccessTokenProvider(hub)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=520)) as session:
        transport = client.iris_transport(session, hub, endpoint, auth.get_token)
        return await client.run(
            tasks, BINDING, BUDGET, endpoint, path, transport, workers=128, reasoning=client.ReasoningStorage.PRIVATE
        )


def acceptable(case: workshop.Example, row: dict) -> bool:
    """Require complete reasoning and an exact final record, ignoring only outer whitespace."""
    return (
        row["finish_reason"] == "stop"
        and not any(v for k, v in row["flags"].items() if k != "reasoning_present")
        and bool(row["reasoning_content"].strip())
        and row["answer"].strip() == case.expected
    )


def matched(cases: list[workshop.Example], rows: dict) -> list[list[workshop.Example]]:
    """Discard one-sided successes to keep the initial and revised counts equally represented."""
    groups = defaultdict(list)
    for case in cases:
        if acceptable(case, rows[case.task.id]):
            groups[case.task.id.rsplit("/", 1)[0]].append(case)
    return [pair for pair in groups.values() if len(pair) == 2]


def export(pairs: list[list[workshop.Example]], rows: dict, output: Path, limit: int) -> None:
    """Keep all six policies equally represented and shuffle before serialization."""
    if output.parent.stat().st_mode & 0o077:
        raise ValueError("Use a private directory")
    buckets = defaultdict(list)
    for pair in pairs:
        buckets[pair[0].rule].append(pair)
    selected = []
    rng = random.Random(SEED)
    for rule in workshop.Rule:
        selected.extend(case for pair in rng.sample(buckets[rule], limit) for case in pair)
    rng.shuffle(selected)
    with output.open("x") as stream:
        output.chmod(0o600)
        for case in selected:
            assistant = dict(
                role="assistant",
                content=case.expected,
                reasoning_content=rows[case.task.id]["reasoning_content"].strip(),
            )
            stream.write(json.dumps({"messages": [*case.task.messages, assistant]}, ensure_ascii=False) + "\n")


@click.command()
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
@click.option("--export", "destination", type=(click.Path(path_type=Path), click.IntRange(1, 256)))
def main(endpoint: str, path: Path, mode: str, destination: tuple[Path, int] | None):
    cases = workshop.panel(SEED, PAIRS)
    tasks = [case.task for case in cases]
    if mode == "collect":
        rows = asyncio.run(generate(tasks, endpoint, path))
    else:
        rows = client.load_rows(path, tasks, BINDING, BUDGET, endpoint)
    if len(rows) != len(tasks):
        raise ValueError("Incomplete teacher panel")
    pairs = matched(cases, rows)
    click.echo(
        dict(
            answers=len(rows),
            passed=sum(acceptable(case, rows[case.task.id]) for case in cases),
            unfinished=sum(row["finish_reason"] != "stop" for row in rows.values()),
            pairs=len(pairs),
            by_rule=dict(Counter(pair[0].rule.value for pair in pairs)),
        )
    )
    if destination:
        export(pairs, rows, *destination)


if __name__ == "__main__":
    main()
