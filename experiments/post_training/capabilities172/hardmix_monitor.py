# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build label-free requests and grade complete Hardmix monitor windows privately."""

import json
from collections import Counter
from pathlib import Path

import click
from tokenizers import Tokenizer

from . import breadth, breadth_format, breadth_report, hardmix_format, practice_report

PANEL_SHA = "3565e941786bdaee65ed94242a0fc2c9ccb8b448aa2b4e57b2b448a704b543fe"
SEED = 172010200
SUBJECTS = breadth.SUBJECTS[1:]


def panel(directory: Path) -> list[dict]:
    rows = json.loads(breadth.checked(directory / "held.json", PANEL_SHA).read_bytes())
    if [row["subject"] for row in rows] != [s for s in SUBJECTS for _ in range(hardmix_format.HELD)]:
        raise ValueError("Unexpected Hardmix monitor order")
    return [{**row, "family": row["subject"]} for row in rows]


def options(row: dict, index: int) -> dict:
    return {**breadth.options(row, index), "seed": SEED + index}


def packet(rows: list[dict]) -> dict:
    return dict(options=[options(row, i) for i, row in enumerate(rows)], groups=Counter(row["subject"] for row in rows))


def read_arm(root: Path, rows: list[dict], tokenizer: Tokenizer) -> tuple[list[practice_report.Result], list[bool]]:
    """Check per-group counters and count strict format compliance separately from correctness."""
    results = practice_report.read_arm(
        root, rows, tokenizer, request_options=options, score=breadth_report.grade, size=hardmix_format.HELD
    )
    compliance = []
    for i, (row, result) in enumerate(zip(rows, results, strict=True)):
        if row["subject"] not in breadth.CHOICE:
            continue
        record = json.loads((root / f"{i}.json").read_bytes())
        ids = record["response"]["choices"][0]["token_ids"]
        text = "" if result.usage.cutoffs or result.usage.unclosed else tokenizer.decode(ids, skip_special_tokens=True)
        item = breadth_format.classify(row["subject"], row["target"], text)
        if item.strict != result.correct:
            raise ValueError("Disagreement on strict grade")
        compliance.append(item.valid)
    return results, compliance


@click.group()
def cli():
    """Prepare private monitoring requests or compare two verified captures."""


@cli.command()
@click.argument("directory", type=click.Path(path_type=Path))
def prepare(directory: Path):
    with (directory / "requests.json").open("xb") as out:
        out.write(json.dumps(packet(panel(directory))).encode())


@cli.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.argument("control", type=click.Path(path_type=Path))
@click.argument("candidate", type=click.Path(path_type=Path))
@click.option("--tokenizer", type=click.Path(path_type=Path), default="scratch/tokenizer/tokenizer.json")
def compare(directory: Path, control: Path, candidate: Path, tokenizer: Path):
    rows = panel(directory)
    if len({json.loads((root / "started.json").read_bytes())["model"] for root in (control, candidate)}) != 2:
        raise ValueError("Expected distinct models")
    tok = Tokenizer.from_file(str(breadth.checked(tokenizer, practice_report.TOKENIZER_SHA)))
    left, a = read_arm(control, rows, tok)
    right, b = read_arm(candidate, rows, tok)
    for i in range(len(rows)):
        prompts = [
            json.loads((root / f"{i}.json").read_bytes())["response"]["prompt_token_ids"]
            for root in (control, candidate)
        ]
        if not prompts[0] or prompts[0] != prompts[1]:
            raise ValueError("Prompt token mismatch")
    report = {"valid_choices": [sum(a), sum(b)]}
    for name, subjects in {
        "all": SUBJECTS,
        "thinking": breadth.MATH[1:],
        "choices": breadth.CHOICE,
        **{s: (s,) for s in SUBJECTS},
    }.items():
        selected = [i for i, row in enumerate(rows) if row["subject"] in subjects]
        report[name] = practice_report.paired([left[i] for i in selected], [right[i] for i in selected])
    click.echo(json.dumps(report))


if __name__ == "__main__":
    cli()
