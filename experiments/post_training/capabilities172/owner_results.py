# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate computing a result, looking it up and copying it into a new layout."""

import json
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.capabilities172 import carry_format as carry
from experiments.post_training.capabilities172 import owner, owner_choice, progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report


class Context(StrEnum):
    HISTORY = "history"
    LOOKUP = "lookup"
    GIVEN = "given"
    SINGLE = "single"


def sources() -> list[owner.Source]:
    """Reserve a new set with no facts from the preceding choice and format studies."""
    earlier = [owner.source(i) for i in range(24)] + owner_choice.sources() + carry.sources()
    return owner_choice.fresh_sources(earlier, "owner-results", "J", "results")


def trials() -> list[carry.Trial]:
    return [t for item in sources() for t in carry.trials(item) if t.requirement == "switch"]


def task(t: carry.Trial, context: Context) -> client.Task:
    """Keep the required answer fixed while changing the work that precedes it."""
    key = f"{context}/{t.id}"
    last = t.messages[-1]["content"]
    if context == Context.HISTORY:
        return client.Task(key, t.messages)
    if context == Context.SINGLE:
        return client.Task(key, ({"role": "user", "content": f"{t.item.problem}\n{last}"},))
    if context == Context.LOOKUP:
        # The low two index bits already select the order and provisional owner.
        reverse = int(t.item.id.rsplit("-", 1)[1]) // 4 % 2
        values = t.item.targets[::-1] if reverse else t.item.targets
        verified = "Verified results for both choices. " + " ".join(
            f"For {x.owner} the result is {x.result}." for x in values
        )
    elif context == Context.GIVEN:
        verified = f"The verified result for the confirmed choice is {t.target.result}."
    else:
        raise ValueError(context)
    suffix = {"role": "user", "content": f"{verified}\n{last}"}
    return client.Task(key, (*t.messages[:-1], suffix))


def panels(items: list[carry.Trial]) -> list[evaluation.Panel]:
    return [
        evaluation._panel(f"result_{context}", evaluation.LONG_BUDGET, [task(t, context) for t in items])
        for context in Context
    ]


def error(t: carry.Trial, row: dict) -> str:
    """Retain every incorrect field in a mutually exclusive error breakdown."""
    if row["finish_reason"] != "stop":
        return "cutoff"
    parsed = carry.parse(row["answer"])
    if parsed is None or row["flags"]["unclosed_think"]:
        return "malformed"
    fmt, actual = parsed
    fields = [k for k in ("owner", "result", "ticket") if getattr(actual, k) != getattr(t.target, k)]
    if fmt != t.current_format:
        fields.append("layout")
    if fields == ["result"]:
        other = next(a for a in t.item.targets if a != t.target)
        return "result_other" if other.result == actual.result else "result_neither"
    return "+".join(fields) or "correct"


def summarize(items: list[carry.Trial], rows: dict) -> dict:
    """Report matched four-way scores and changes within each underlying problem."""
    cells = {context: defaultdict(list) for context in Context}
    errors = {context: defaultdict(Counter) for context in Context}
    failure_pairs = {context: Counter() for context in Context if context != Context.HISTORY}
    for t in items:
        original = error(t, rows[task(t, Context.HISTORY).id])
        for context in Context:
            row = rows[task(t, context).id]
            kind = error(t, row)
            errors[context][t.item.domain][kind] += 1
            if context != Context.HISTORY:
                failure_pairs[context][f"{original}/{kind}"] += 1
            grouped = cells[context][f"{t.initial_format}_{t.action}"]
            grouped.append(report._outcome(row, t.item.id, t.item.domain, kind == "correct"))
    if any(len(v) != 4 for v in cells.values()):
        raise ValueError("All four format and decision branches are required")
    joint = {k: progress.all_pass(v) for k, v in cells.items()}
    comparisons = {}
    for before, after in (
        (Context.HISTORY, Context.LOOKUP),
        (Context.HISTORY, Context.GIVEN),
        (Context.HISTORY, Context.SINGLE),
        (Context.LOOKUP, Context.GIVEN),
    ):
        comparisons[f"{before}_to_{after}"] = progress.paired(joint[before], joint[after])
    return {
        "joint": {k: progress.counts(v) for k, v in joint.items()},
        "branches": {k: {s: progress.counts(v) for s, v in group.items()} for k, group in cells.items()},
        "by_domain": {
            k: {s: progress.counts([r for r in v if r.stratum == s]) for s in owner_choice.DOMAINS}
            for k, v in joint.items()
        },
        "errors": errors,
        "changes": failure_pairs,
        "comparisons": comparisons,
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Compare owner decisions with and without a verified result."""
    items = trials()
    rows = state_eval.collect_or_load(directory, panels(items), evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        result = summarize(items, rows)
        (directory / "owner_results.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
