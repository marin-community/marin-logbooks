# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze an independent set without publishing or inspecting individual test items."""

import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, confirmation, screen


def cases(key: str, prompt: screen.Prompt, per_cell: int) -> list[confirmation.Case]:
    """Match both histories to one balanced direct-execution control per base problem."""
    rows = []
    for domain in confirmation.Domain:
        for skill in screen.Skill:
            for index in range(per_cell):
                for selected in (False, True):
                    rows.append(confirmation.case_for(key, domain, skill, index, selected, prompt))
                rows.append(confirmation.case_for(key, domain, skill, index, index % 4 in (0, 3), prompt, plain=True))
    random.Random(23330).shuffle(rows)
    return rows


def verify(rows: list[confirmation.Case]) -> dict:
    """Reject degenerate contrasts and check that preserving a stale answer always fails."""
    texts = Counter(client._digest(c.task.messages) for c in rows)
    if max(texts.values()) > 1:
        raise ValueError("Repeated input")
    pairs = {}
    max_characters = 0
    for c in rows:
        if not c.task.id.startswith("plain/"):
            pairs.setdefault((c.domain, c.skill, c.index), []).append(c)
        max_characters = max(max_characters, sum(len(m["content"]) for m in c.task.messages))
        for correct in (True, False):
            obj = c.target
            if not correct:
                obj["result"] = c.job.answer[int(not c.selected)]
            answer = "|".join(obj[k] for k in c.columns) if c.columns else json.dumps(obj)
            outcome = confirmation.score(
                c,
                dict(
                    answer=answer,
                    flags=dict(unclosed_think=False),
                    finish_reason="stop",
                    usage=dict(completion_tokens=10),
                ),
            )
            if outcome.solved != correct or not outcome.retained:
                raise ValueError("Incorrect contrast grade")
    for a, b in pairs.values():
        if a.job != b.job or a.columns != b.columns or a.target == b.target:
            raise ValueError("The contrast changed a neighboring requirement or lost its effect")
    return dict(
        inputs=len(rows),
        pairs=len(pairs),
        max_characters=max_characters,
        digest=client._digest([asdict(c) for c in rows]),
    )


@click.command()
@click.argument("key", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--per-cell", type=click.IntRange(50, 500), default=50)
def main(key: Path, per_cell: int) -> None:
    """Print panel commitments for each eligible release prompt without showing any test answers."""
    seed = key.read_text().strip()
    if not seed or per_cell % 2:
        raise click.UsageError("Require a private seed and an even cell size")
    for prompt in screen.CUES:
        click.echo(json.dumps({"prompt": prompt, **verify(cases(seed, prompt, per_cell))}))


if __name__ == "__main__":
    main()
