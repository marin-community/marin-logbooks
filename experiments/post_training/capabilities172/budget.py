# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the same hard questions with a longer maximum generation."""

import asyncio
import json
import re
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import hard
from experiments.post_training.hierarchy163 import edit_report, edit_study

LIMIT = 4096


def followup() -> list[edit_study.Trial]:
    """Collect a long neutral control and a concise reasoning cue under the original short limit."""
    result: list[edit_study.Trial] = []
    for t in hard.panel("heldout"):
        if not t.thinking:
            continue
        if t.case.variant == "neutral":
            result.append(replace(t, max_tokens=LIMIT))
            continue
        note = (
            "Keep private reasoning brief. Track only the necessary changes, check the result once and finish promptly."
        )
        first, *rest = t.case.messages
        changed = {**first, "content": first["content"] + "\n" + note}
        result.append(replace(t, case=replace(t.case, messages=(changed, *rest))))
    return result


def panel() -> list[edit_study.Trial]:
    return [
        replace(t, max_tokens=LIMIT)
        for t in hard.panel("heldout")
        if t.thinking and t.case.variant in ("direct", "conflict")
    ]


def compare(path: Path, reference: Path, model: str, extra: bool = False) -> dict:
    trials = followup() if extra else panel()
    base = hard.panel("heldout")
    short = edit_study.load_rows(reference, base, edit_study.MODELS[model])
    long = edit_study.load_rows(path, trials, edit_study.MODELS[model])
    if len(short) != len(base) or len(long) != len(trials):
        raise ValueError("Incomplete panel")
    if len({r["endpoint"] for r in [*short.values(), *long.values()]}) != 1:
        raise ValueError("Different endpoints")
    output = {}
    for kind in sorted({t.case.variant for t in trials}):
        for domain in ["all", *sorted({t.case.domain for t in trials})]:
            group = [t for t in trials if t.case.variant == kind and domain in ("all", t.case.domain)]
            outcomes = [
                {
                    t.key: (t.case.domain + dict(t.case.metadata)["level"], rows[t.key]["scores"]["correct"])
                    for t in group
                }
                for rows in (short, long)
            ]
            capped = [t.key for t in group if short[t.key]["finish"] == "length"]
            output[f"{kind}/{domain}"] = {
                "paired": edit_report._paired(*outcomes),
                "truncated": [len(capped), sum(long[t.key]["finish"] == "length" for t in group)],
                "recovered_short_truncations": sum(long[k]["scores"]["correct"] for k in capped),
                "tokens": [edit_report._tokens(group, rows) for rows in (short, long)],
                "distractor": [sum(rows[t.key]["scores"]["distractor"] for t in group) for rows in (short, long)],
            }
    return output


@click.command()
@click.argument("model", type=click.Choice(edit_study.MODELS))
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--reference", type=click.Path(path_type=Path, exists=True))
@click.option("--tag")
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--followup", "extra", is_flag=True)
def main(model: str, path: Path, reference: Path | None, tag: str | None, workers: int, extra: bool) -> None:
    """Use --tag for inference or --reference for a paired scorecard."""
    if reference:
        click.echo(json.dumps(compare(path, reference, model, extra), indent=2))
        return
    if not tag or not re.fullmatch("[a-z0-9-]+", tag):
        raise click.BadParameter("Supply a registered tag")
    asyncio.run(
        edit_study.run(
            followup() if extra else panel(), f"ih163-edit-{model}-{tag}", edit_study.MODELS[model], path, workers
        )
    )


if __name__ == "__main__":
    main()
