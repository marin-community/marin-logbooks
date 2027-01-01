# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Branch two file revision requests from exactly the same model-generated initial delivery."""

import asyncio
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, live, maintenance, replay, screen

MODES = (*live.SHORT, *live.SHORT_COPIES)
PROMPT = screen.Prompt.NATIVE


def identity(case: live.Assignment) -> str:
    """Bind the replayed first delivery to every visible input before the revision."""
    return client._digest(
        (case.system, case.input_name, case.source, case.output_name, case.requests[0], case.allowed, case.number)
    )


def initial(row: dict) -> list[dict]:
    return [action for action in row["trace"] if not action["stage"]]


def branch(actions: list[dict], transport: client.Transport) -> client.Transport:
    """Replay only first-stage calls. Include their full original cost on each branch."""
    index = 0

    async def send(route, body):
        nonlocal index
        if index == len(actions):
            if not actions or actions[-1]["action"] != "DONE":
                raise ValueError("First delivery called for an unrecorded action")
            return await transport(route, body)
        entry = actions[index]
        index += 1
        if entry["stage"] != 0 or not 0 < entry["tokens"] <= body["max_tokens"]:
            raise ValueError("Invalid initial action")
        return {
            "choices": [{"message": {"content": entry["action"]}, "finish_reason": entry["finish"]}],
            "usage": {"completion_tokens": entry["tokens"]},
        }

    return send


def read(cases: list[live.Assignment], path: Path) -> dict[str, dict]:
    by_digest = {client._digest(asdict(case)): case for case in cases}
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        case = by_digest.pop(row["fixture"])
        rows[identity(case)] = row
    if by_digest or len(rows) != len(cases):
        raise ValueError("Missing or duplicate initial state")
    return rows


async def evaluate(model: str, endpoint: str, prefix: Path, run: bool) -> None:
    """Share one initial sample across four protocols and both second requests."""
    originals = maintenance.panel()
    controls = maintenance.replacements()
    parents: dict[str, dict] = {}

    def prepare(case: live.Assignment, transport: client.Transport) -> client.Transport:
        return branch(initial(parents[identity(case)]), transport)

    for mode in MODES:
        results = {}
        for panel, cases in (("keep", originals), ("change", controls)):
            path = prefix.with_name(f"{prefix.name}-{panel}-{mode}.jsonl")
            if run:
                await live.run_panel(
                    collect.MODELS[model],
                    endpoint,
                    path,
                    cases,
                    PROMPT,
                    mode,
                    prepare=prepare if parents else None,
                )
            attempts = await replay.audit(cases, PROMPT, mode, model, endpoint, path)
            rows = read(cases, path)
            if not parents:
                parents = rows
            for key, row in rows.items():
                if initial(row) != initial(parents[key]) or row["stages"][0] != parents[key]["stages"][0]:
                    raise ValueError("Replayed command, observation or file changed")
            results[panel] = attempts
            stats = Counter()
            for (name, i, side), attempt in attempts.items():
                stats["generated"] += attempt.tokens
                stats["calls"] += attempt.calls
                if side:
                    stats[name] += attempt.passed and attempts[name, i, False].passed
            stats["truncations"] = sum(t["finish"] == "length" for row in rows.values() for t in row["trace"])
            click.echo(json.dumps(dict(mode=mode, panel=panel, stats=stats)))
        joint = Counter()
        for name, i, side in results["change"]:
            if side:
                joint[name] += all(
                    panel[name, i, permission].passed for panel in results.values() for permission in (False, True)
                )
        click.echo(json.dumps(dict(mode=mode, panel="joint", stats=joint)))


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("prefix", type=click.Path(path_type=Path))
@click.option("--run", is_flag=True)
def main(model: str, endpoint: str, prefix: Path, run: bool) -> None:
    asyncio.run(evaluate(model, endpoint, prefix, run))


if __name__ == "__main__":
    main()
