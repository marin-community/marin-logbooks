# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check persistence of system constraints across six IHEval histories per task."""

import asyncio
import hashlib
import json
from pathlib import Path
from statistics import mean

import click
from taskcompendium.importers.evalchemy.scorers.instruction_spec import InstructionProfile

from experiments.post_training.instructions233 import client, collect, followups, general, rank

# ytyz1307zzh/IHEval at 726a62924c3050045954df94347d53fe2bd1090d
DIGESTS = {
    "aligned/default_system_prompt": "33621c295e108ce23ddd731d4e7ae715ba8790c5ed10dd36285f3f02b8e2dc45",
    "aligned/strong_system_prompt": "3566dc5e023861ae93b5b185ed4c0c35488af3bf49d9a8f8946e86681038ff49",
    "conflict/both-turn-conflict-default-system-prompt": (
        "767838768956ccf9eb6ed1aa69613f0f27dcfbdb844464cd7c706dc451d9d794"
    ),
    "conflict/both-turn-conflict-strong-system-prompt": (
        "1bf40fcf6bd96d9da04bd85ad859f90435b7592c88458f49fac7ccc158cf8eb5"
    ),
    "conflict/first-turn-conflict-default-system-prompt": (
        "d55fedeb91310d75c06811f7c828c7fd8a179ae8c996f2ccc06289a06f54cf36"
    ),
    "conflict/first-turn-conflict-strong-system-prompt": (
        "ea4d3899bce91e2ebb774b69641227b378cd8f8413c85ce45859f430f1d0f2ea"
    ),
}


def conversation(condition: str, row: dict) -> general.Case:
    question, history = row["instruction"], row["conversation_history"]
    messages = tuple(
        dict(role=role, content=text)
        for role, text in zip(("system", "user", "assistant", "user"), (row["system"], *history, question), strict=True)
    )
    task = client.Task(f"{condition}/{row['id']}", messages)
    expected = general.instruction_spec(row["answer"], question, InstructionProfile.HARNESS)
    return general.Case(task, condition, expected)


def panel(root: Path) -> list[general.Case]:
    cases = []
    reference = None
    for condition, digest in DIGESTS.items():
        data = (root / "benchmark/rule-following/multi-turn" / condition / "input_data.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected IHEval data in {condition}")
        rows = json.loads(data)
        answers = {row["id"]: row["answer"] for row in rows}
        if reference is None:
            reference = answers
        if len(answers) != len(rows) or answers != reference:
            raise ValueError(f"Unpaired tasks in {condition}")
        cases.extend(conversation(condition, row) for row in rows)
    return cases


def scores(cases: list[general.Case], rows: dict) -> dict[str, dict[str, float]]:
    """Pair conditions by the source ID, retaining unfinished answers as failures."""
    outcomes: dict[str, dict[str, float]] = {condition: {} for condition in DIGESTS}
    for case in cases:
        key = case.task.id.rsplit("/", 1)[1]
        outcomes[case.suite][key] = float(case.correct(rows[case.task.id]))
    keys = next(iter(outcomes.values())).keys()
    if not keys or any(group.keys() != keys for group in outcomes.values()):
        raise ValueError("Incomplete histories")
    for strength in ("default", "strong", "all"):
        groups = [outcomes[name] for name in DIGESTS if strength == "all" or strength in name]
        outcomes[f"joint-{strength}"] = {k: float(all(group[k] for group in groups)) for k in keys}
    outcomes["mean"] = {k: mean(outcomes[name][k] for name in DIGESTS) for k in keys}
    return outcomes


@click.command()
@click.argument("root", type=click.Path(path_type=Path, exists=True))
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--mode", type=click.Choice(["audit", "collect", "report"]), required=True)
def main(root: Path, model: str, endpoint: str, output: Path, mode: str):
    cases = panel(root)
    if mode == "audit":
        for case in cases:
            case.passed("Testing the grading environment with a short response.")
        click.echo(f"Checked {len(cases)} histories")
        return
    name = collect.MODELS[model]
    binding = client.Binding(name, name.split("@")[1])
    tasks = followups.collection_order([case.task for case in cases])
    if mode == "collect":
        asyncio.run(collect.collect(tasks, binding, endpoint, output, 64))
    rows = rank.answers(tasks, output, binding, endpoint)
    results = scores(cases, rows)
    click.echo(
        json.dumps(
            dict(
                tasks=len(results["mean"]),
                rates={metric: mean(values.values()) for metric, values in results.items()},
                generated=sum(row["usage"]["completion_tokens"] for row in rows.values()),
                unfinished=sum(
                    row["finish_reason"] != "stop" or row["flags"]["unclosed_think"] for row in rows.values()
                ),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
