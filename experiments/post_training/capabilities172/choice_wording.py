# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Vary one placeholder in otherwise identical single-turn owner requests."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import carry_format as carry
from experiments.post_training.capabilities172 import owner, owner_choice, owner_results, progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

PLACEHOLDERS = ("owner", "value", "confirmed value")


def trials() -> list[carry.Trial]:
    prior = [owner.source(i) for i in range(24)] + owner_choice.sources() + carry.sources() + owner_results.sources()
    items = owner_choice.fresh_sources(prior, "choice-wording", "W", "wording")
    return [t for item in items for t in carry.trials(item) if t.requirement == "switch"]


def task(t: carry.Trial, placeholder: str) -> client.Task:
    """Use identical facts, owner decision, and layout for each placeholder."""
    initial = owner_results.task(t, owner_results.Context.SINGLE)
    (message,) = initial.messages
    text = message["content"]
    if text.count("<owner>") != 1:
        raise ValueError("Expected one choice slot")
    key = placeholder.replace(" ", "_")
    return client.Task(f"{key}/{t.id}", (dict(message, content=text.replace("<owner>", f"<{placeholder}>")),))


def summarize(items: list[carry.Trial], rows: dict) -> dict:
    """Pair all four responses on each question and preserve individual error counts."""
    scores = {}
    contrasts = {}
    errors = defaultdict(Counter)
    for domain in ("all", *owner_choice.DOMAINS):
        groups = {}
        for name in PLACEHOLDERS:
            cells = defaultdict(list)
            for t in items:
                if domain != "all" and t.item.domain != domain:
                    continue
                r = rows[task(t, name).id]
                kind = owner_results.error(t, r)
                errors[f"{domain}/{name}"][kind] += 1
                if kind == "owner":
                    parsed = carry.parse(r["answer"])
                    assert parsed is not None
                    if parsed[1].owner in ("x", "owner", "value"):
                        errors[f"{domain}/{name}"]["label_only"] += 1
                cells[t.initial_format, t.action].append(report._outcome(r, t.item.id, t.item.domain, kind == "correct"))
            if len(cells) != 4:
                raise ValueError("Missing branch")
            joint = groups[name] = progress.all_pass({f"{k[0]}_{k[1]}": v for k, v in cells.items()})
            scores[f"{domain}/{name}"] = progress.counts(joint)
        for name in PLACEHOLDERS[1:]:
            contrasts[f"{domain}/{name}"] = progress.paired(groups["owner"], groups[name])
    return {"scores": scores, "paired": contrasts, "errors": errors}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Evaluate a fresh set of owner choices without an example response."""
    items = trials()
    tasks = [task(t, name) for t in items for name in PLACEHOLDERS]
    panel = evaluation._panel("choice_wording", evaluation.LONG_BUDGET, tasks)
    rows = state_eval.collect_or_load(directory, [panel], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "choice_wording.json").write_text(
            json.dumps(summarize(items, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
