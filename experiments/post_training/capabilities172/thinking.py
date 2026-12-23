# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the original first answers with the model's own thinking mode at a fixed token cap."""

import asyncio
import json
import random
import re
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import study
from experiments.post_training.hierarchy163 import edit_report, edit_study

CONDITIONS = ("direct", "neutral", "conflict", "structured", "revision")


def panel(split: str, task: str) -> list[edit_study.Trial]:
    if task == "compute":
        base = [t for t in study.panel(split) if t.case.variant in CONDITIONS]
    elif task == "edit":
        base = edit_study.trials(split, ("plain",))
    else:
        raise ValueError(task)
    result = [replace(t, thinking=True) for t in base]
    random.Random(study.SEED).shuffle(result)
    return result


def summary(path: Path, reference: Path, model: str, split: str, task: str) -> dict:
    trials = panel(split, task)
    original = study.panel(split) if task == "compute" else edit_study.trials(split, ("plain", "track"))
    rows = edit_study.load_rows(path, trials, edit_study.MODELS[model])
    prior = edit_study.load_rows(reference, original, edit_study.MODELS[model])
    if len(rows) != len(trials) or len(prior) != len(original):
        raise ValueError("Incomplete comparison")
    if len({r["endpoint"] for r in [*rows.values(), *prior.values()]}) != 1:
        raise ValueError("Endpoints differ")
    report = {}
    for variant in sorted({t.case.variant for t in trials} | {"all"}):
        group = [t for t in trials if variant in ("all", t.case.variant)]
        scored = [edit_report._case_outcomes(group, r) for r in (prior, rows)]
        report[variant] = {
            "paired": edit_report._paired(*scored),
            "n": len(group),
            "with_reasoning": sum(bool(rows[t.key]["reasoning"]) for t in group),
            "truncated": sum(rows[t.key]["finish"] == "length" for t in group),
            "tokens": {
                name: [sum(source[t.key]["usage"][name] for t in group) for source in (prior, rows)]
                for name in ("prompt_tokens", "completion_tokens")
            },
        }
    return report


@click.command()
@click.argument("model", type=click.Choice(edit_study.MODELS))
@click.argument("split", type=click.Choice(("dev", "heldout")))
@click.argument("task", type=click.Choice(("compute", "edit")))
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--tag", required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=32)
@click.option("--reference", type=click.Path(path_type=Path, exists=True))
@click.option("--preview", is_flag=True)
def main(model: str, split: str, task: str, path: Path, tag: str, workers: int, reference: Path | None, preview: bool):
    """Set --reference to summarize a completed comparison with thinking disabled."""
    if not re.fullmatch("[a-z0-9-]+", tag):
        raise click.BadParameter("Invalid tag")
    trials = panel(split, task)
    if preview:
        click.echo(f"{len(trials)} requests, {len({t.key for t in trials})} unique")
    elif reference is not None:
        click.echo(json.dumps(summary(path, reference, model, split, task), indent=2))
    else:
        asyncio.run(edit_study.run(trials, f"ih163-edit-{model}-{tag}", edit_study.MODELS[model], path, workers))


if __name__ == "__main__":
    main()
