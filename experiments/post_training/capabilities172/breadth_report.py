# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit the paired breadth diagnostic and emit only aggregates."""

import json
import re
from pathlib import Path

import click
import numpy as np
from tokenizers import Tokenizer

from . import breadth, practice_report, release_practice

PANEL_SHA = "2ceb19aa2c09b84a7fe2587d020a013dcd675a3b477c2881152cd833b5a543ce"


def grade(row: dict, index: int, answer: str) -> bool:
    if row["subject"] in breadth.CHOICE:
        return re.fullmatch(re.escape(row["target"]) + r"[.!]?", answer.strip(), re.I) is not None
    family = "algebra" if row["subject"] in breadth.MATH else "gsm"
    return practice_report.grade({**row, "family": family}, index, answer)


def load_arm(root: Path, rows: list[dict], tokenizer: Tokenizer) -> list[practice_report.Result]:
    return practice_report.read_arm(root, rows, tokenizer, request_options=breadth.options, score=grade)


def accuracy_interval(differences: np.ndarray) -> list[float]:
    """Pair the two draws per question, then resample questions within each subject."""
    per_question = differences.mean(axis=0)
    rng = np.random.default_rng(breadth.SEED)
    means = np.zeros(10000)
    for subject in per_question:
        means += rng.choice(subject, size=(len(means), len(subject))).mean(axis=1) / len(per_question)
    return np.quantile(means, [0.025, 0.975]).tolist()


def compare(left: list[practice_report.Result], right: list[practice_report.Result], subjects: int) -> dict:
    stats = practice_report.paired(left, right)
    differences = np.array([int(b.correct) - int(a.correct) for a, b in zip(left, right, strict=True)])
    by_draw = differences.reshape(breadth.DRAWS, subjects, release_practice.ITEMS)
    stats["delta_by_draw"] = by_draw.mean(axis=(1, 2)).tolist()
    stats["delta_ci"] = accuracy_interval(by_draw)
    stats["lost_both"] = int((by_draw == -1).all(axis=0).sum())
    stats["gained_both"] = int((by_draw == 1).all(axis=0).sum())
    return stats


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--tokenizer", type=click.Path(path_type=Path), default="scratch/tokenizer/tokenizer.json")
def report(directory: Path, tokenizer: Path):
    rows = breadth.expanded(json.loads(breadth.checked(directory / "panel.json", PANEL_SHA).read_bytes()))
    tok = Tokenizer.from_file(str(breadth.checked(tokenizer, practice_report.TOKENIZER_SHA)))
    roots = [directory / arm for arm in ("release", "prefmem")]
    if len({json.loads((root / "started.json").read_bytes())["model"] for root in roots}) != 2:
        raise ValueError("Expected distinct models")
    left, right = [load_arm(root, rows, tok) for root in roots]
    groups = {
        "all": breadth.SUBJECTS,
        "thinking": breadth.MATH,
        "direct": ("gsm", *breadth.CHOICE),
        "choices": breadth.CHOICE,
        **{s: (s,) for s in breadth.SUBJECTS},
    }
    result = {}
    for group, subjects in groups.items():
        indices = [i for i, r in enumerate(rows) if r["subject"] in subjects]
        result[group] = compare([left[i] for i in indices], [right[i] for i in indices], len(subjects))
    click.echo(json.dumps(result))


if __name__ == "__main__":
    report()
