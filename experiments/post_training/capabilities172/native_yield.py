# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate coverage of compact correct native responses from private diagnostics."""

import json
from collections import defaultdict
from pathlib import Path

import click
from tokenizers import Tokenizer

from . import (
    breadth,
    breadth_report,
    early_finish_report,
    hardmix_monitor,
    practice_report,
    release_practice,
    release_worked,
)
from .practice_report import Result

LIMITS = (512, 1024, 1302)


def coverage(draws: list[list[Result]]) -> dict:
    """Count distinct questions, charging all attempts including failed and long replies."""
    n = len(draws[0])
    for draw in draws[1:]:
        practice_report.paired(draws[0], draw)
    costs = [sum(row.usage.generated for row in draw) for draw in draws]
    counts = {}
    for limit in LIMITS:
        covered = set()
        added = []
        for draw in draws:
            eligible = {
                i
                for i, row in enumerate(draw)
                if row.correct
                and early_finish_report.clean_reply(row)
                and row.usage.with_reasoning
                and row.usage.generated <= limit
            }
            added.append(len(eligible - covered))
            covered.update(eligible)
        counts[limit] = added
    return dict(questions=n, generated=costs, added=counts)


def summarize(rows: list[dict], draws: list[list[Result]], levels: dict[tuple[str, str], str]) -> dict:
    """Group the same questions by subject and source difficulty before counting."""
    if any(len(draw) != len(rows) for draw in draws):
        raise ValueError("Unmatched rows and draws")
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        subject = row["subject"]
        if subject not in breadth.MATH[1:]:
            continue
        level = levels[subject, row["question"]]
        if level not in ("Level 4", "Level 5"):
            continue
        for group in (f"{subject} {level}", level, "both"):
            groups[group].append(i)
    return {name: coverage([[draw[i] for i in indices] for draw in draws]) for name, indices in groups.items()}


@click.command()
@click.argument("study", type=click.Path(path_type=Path))
@click.option("--tokenizer", type=click.Path(path_type=Path), default="scratch/tokenizer/tokenizer.json")
def report(study: Path, tokenizer: Path):
    directory, hard, early = (study / name for name in ("breadth", "hardmix", "early-finish"))
    roots = [directory / "release", directory / "tail-release", hard / "release", early / "release"]
    if len({json.loads((root / "started.json").read_bytes())["model"] for root in roots}) != 1:
        raise ValueError("Different release models")
    tok = Tokenizer.from_file(str(breadth.checked(tokenizer, practice_report.TOKENIZER_SHA)))
    levels = breadth_report.source_levels(directory)
    rows = json.loads(breadth.checked(directory / "panel.json", breadth_report.PANEL_SHA).read_bytes())
    held = hardmix_monitor.panel(hard)
    fresh = json.loads(breadth.checked(early / "panel.json", early_finish_report.PANEL_SHA).read_bytes())
    templates = [
        release_worked.pattern(row["question"]) for row in rows + held + fresh if row["subject"] in breadth.MATH[1:]
    ]
    if len(set(templates)) != len(templates):
        raise ValueError("Overlapping question templates")
    expanded = breadth.expanded(rows)
    first = breadth_report.load_arm(roots[0], expanded[: breadth_report.FIRST_SIZE], tok)
    tail = practice_report.read_arm(
        roots[1],
        expanded[breadth_report.TAIL_START :],
        tok,
        request_options=breadth_report.tail_options,
        score=breadth_report.grade,
    )
    offset = release_practice.ITEMS
    hard_draw, _ = hardmix_monitor.read_arm(roots[2], held, tok)
    prompts = json.loads(breadth.checked(early / "prompt_ids.json", early_finish_report.PROMPTS_SHA).read_bytes())
    native = early_finish_report.read_baseline(early, fresh, prompts, tok)[: len(fresh)]
    output = {
        "breadth": summarize(rows[offset:], [first[offset:], tail], levels),
        "hardmix": summarize(held, [hard_draw], levels),
        "early": summarize(fresh, [native], levels),
    }
    click.echo(json.dumps(output))


if __name__ == "__main__":
    report()
