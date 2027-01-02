# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Post hoc format sensitivity on verified breadth records. Keep primary grades unchanged."""

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import click
from tokenizers import Tokenizer

from . import breadth, breadth_report, practice_report, release_practice

LABELS = {"science": "[A-D]", "boolq": "(?:yes|no)", "wino": "[AB]"}


@dataclass(frozen=True)
class Choice:
    valid: bool
    strict: bool
    terminal_box: bool
    recovered: bool


def classify(subject: str, target: str, text: str) -> Choice:
    """Check the requested form and separately test a single terminal boxed option."""
    label = LABELS[subject]
    text = text.strip()
    direct = re.fullmatch(rf"({label})[.!]?", text, re.I)
    box = re.search(r"\\boxed\{\s*(" + label + r")\s*\}[.!]?$", text, re.I)
    terminal = box is not None and text.count(r"\boxed{") == 1
    return Choice(
        direct is not None,
        direct is not None and direct[1].casefold() == target.casefold(),
        terminal,
        terminal and box is not None and box[1].casefold() == target.casefold(),
    )


def read_choice(directory: Path, index: int, row: dict, arm: str, tokenizer: Tokenizer) -> Choice:
    root, local = directory / arm, index
    if arm == "release" and index >= breadth_report.TAIL_START:
        root, local = directory / "tail-release", index - breadth_report.TAIL_START
    record = json.loads((root / f"{local}.json").read_bytes())
    if record["index"] != local or record["request"] != release_practice.request_hash(breadth.options(row, index)):
        raise ValueError("Choice request mismatch")
    response = record["response"]
    usage = release_practice.usage(response)
    text = (
        ""
        if usage.cutoffs or usage.unclosed
        else tokenizer.decode(response["choices"][0]["token_ids"], skip_special_tokens=True)
    )
    return classify(row["subject"], row["target"], text)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--window", type=click.Choice(breadth_report.Window, case_sensitive=False), required=True)
@click.option("--tokenizer", type=click.Path(path_type=Path), default="scratch/tokenizer/tokenizer.json")
def report(directory: Path, window: breadth_report.Window, tokenizer: Path):
    """Summarize the same choice requests in both arms after the primary audit."""
    rows = breadth.expanded(json.loads(breadth.checked(directory / "panel.json", breadth_report.PANEL_SHA).read_bytes()))
    tok = Tokenizer.from_file(str(breadth.checked(tokenizer, practice_report.TOKENIZER_SHA)))
    groups: dict[str, Counter] = {key: Counter() for key in ("choices", *breadth.CHOICE)}
    for index in breadth_report.matched_indices(window):
        row = rows[index]
        subject = row["subject"]
        if subject not in breadth.CHOICE:
            continue
        release, prefmem = [read_choice(directory, index, row, arm, tok) for arm in ("release", "prefmem")]
        loss = release.strict and not prefmem.strict
        for counts in (groups[subject], groups["choices"]):
            counts.update(
                n=1,
                lost=int(loss),
                invalid_losses=int(loss and not prefmem.valid),
                recovered_losses=int(loss and prefmem.recovered),
            )
            for name, item in (("release", release), ("prefmem", prefmem)):
                counts[name + "_valid"] += int(item.valid)
                counts[name + "_strict"] += int(item.strict)
                counts[name + "_box"] += int(item.terminal_box)
                counts[name + "_recovered"] += int(item.recovered)
    click.echo(json.dumps(groups))


if __name__ == "__main__":
    report()
