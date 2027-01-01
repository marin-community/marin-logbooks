# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare shell pipelines and literal writes across three development workflows."""

import asyncio
import json
import random
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.instructions233 import collect, live, replay, screen, shell_practice

COUNT = 24
START = 23370
MODES = (live.ActionMode.GROUP, live.ActionMode.LITERAL)
REVISION_MODES = (live.ActionMode.PRESERVE, live.ActionMode.REFRESH)


def explicit_check(case: live.Assignment) -> live.Assignment:
    """State the readback command in the workspace policy as in the visits task."""
    policy = case.system.replace("its own RUN cat command", f"its own RUN cat {case.output_name} command")
    return replace(case, system=policy)


def panel() -> list[live.Assignment]:
    """Use new data draws for concert programs, gauge calibration and visit totals."""
    cases = []
    for index in range(START, START + COUNT):
        for side in (True, False):
            cases.append(explicit_check(shell_practice.program(index, side).task))
            cases.append(explicit_check(shell_practice.readings(index, side).task))
            cases.append(live.assignment(index, side))
    random.Random(23370).shuffle(cases)
    return cases


def workflow(filename: str) -> str:
    if filename.endswith(".md"):
        return "concert"
    if filename == live.REPORT:
        return "visits"
    if filename in ("normalized.dat", "new.txt", "selected.log"):
        return "gauge"
    raise ValueError(filename)


async def attempts(model: str, endpoint: str, path: Path, mode: live.ActionMode, command: str) -> dict:
    """Re-execute successful commands, then pair by workflow and source index."""
    cases = panel()
    file = path.with_name(f"{path.name}-{mode.value}.jsonl")
    prompt = screen.Prompt.NATIVE
    if command == "collect":
        await live.run_panel(collect.MODELS[model], endpoint, file, cases, prompt, mode)
    result = await replay.audit(cases, prompt, mode, model, endpoint, file)
    grouped = {(workflow(name), index, side): attempt for (name, index, side), attempt in result.items()}
    if len(grouped) != len(cases):
        raise ValueError("Non-unique development episode")
    return grouped


@click.command()
@click.argument(
    "model",
    type=click.Choice(
        [
            "snowball",
            "revision",
            "guided",
            "actions",
            "partial",
            "short",
            "broad",
            "permissions",
            "prompted",
            "grades",
            "dropless",
            "repeat",
            "variety",
            "variety2",
            "variety3",
            "index",
            "transcript",
            "recorded",
            "static",
            "negotiated",
        ]
    ),
)
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
@click.option(
    "--study",
    type=click.Choice(
        [
            "writes",
            "revision",
            "scope",
            "examples",
            "history",
            "regroup",
            "review",
            "rewrite",
            "actions",
            "routing",
            "assemble",
            "programs",
            "reconsider",
            "lines",
            "tools",
            "index",
        ]
    ),
    default="writes",
)
def main(model: str, endpoint: str, path: Path, mode: str, study: str) -> None:
    actions = {
        "writes": MODES,
        "actions": (live.ActionMode.GROUP, live.ActionMode.DIRECT),
        "revision": REVISION_MODES,
        "scope": live.REOPEN,
        "examples": live.EXPLAIN,
        "history": live.HISTORY,
        "regroup": live.REGROUP,
        "review": live.CHECKED,
        "rewrite": live.REWRITES,
        "routing": live.ROUTING,
        "assemble": live.REASSEMBLE,
        "programs": live.PROGRAMS,
        "index": (live.ActionMode.INDEX_ADAPT, live.ActionMode.INDEX_FRAME),
        "reconsider": live.RECONSIDER,
        "lines": live.LINES,
        "tools": live.TOOLS,
    }[study]
    before, after = [asyncio.run(attempts(model, endpoint, path, action, mode)) for action in actions]
    click.echo(json.dumps(replay.comparison(before, after)))


if __name__ == "__main__":
    main()
