# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare the private numerical and knowledge panels for the transfer diagnostic."""

import hashlib
import json
import random
from collections import Counter
from decimal import Decimal
from enum import StrEnum
from fractions import Fraction
from pathlib import Path

import click
from levanter.tokenizers import load_tokenizer

from . import (
    breadth,
    breadth_report,
    hardmix,
    hardmix_format,
    hardmix_monitor,
    practice_report,
    release_practice,
    release_worked,
)

SEED = 172010400
WIDTHS = (4, 6, 8, 10)
PER_LABEL = 8


class Form(StrEnum):
    INTEGER = "Integer"
    DECIMAL = "Float"
    FRACTION = "Fraction"
    SCIENTIFIC = "ScientificNotation"


def operands(rng: random.Random, width: int, form: Form) -> tuple[str, str]:
    def number() -> int:
        return rng.randrange(10 ** (width - 1), 10**width)

    def draw() -> str:
        n = number()
        if form == Form.INTEGER:
            return str(n)
        if form == Form.DECIMAL:
            return format(Decimal(n).scaleb(-width // 2), "f")
        if form == Form.FRACTION:
            return f"{n}/{number()}"
        return format(Decimal(n).scaleb(rng.randrange(1, 9)), "e")

    return draw(), draw()


def solve(left: str, right: str, operation: str, form: Form) -> str:
    """Cross-check a formatted exact answer with rational arithmetic."""
    if operation not in ("+", "*"):
        raise ValueError("Unsupported operation")
    a, b = Fraction(left), Fraction(right)
    expected = a + b if operation == "+" else a * b
    if form == Form.FRACTION:
        target = f"{expected.numerator}/{expected.denominator}"
    else:
        x, y = Decimal(left), Decimal(right)
        value = x + y if operation == "+" else x * y
        if form == Form.SCIENTIFIC:
            mantissa, exponent = format(value.normalize(), "e").split("e")
            target = (mantissa if "." in mantissa else mantissa + ".0") + "e" + str(int(exponent))
        else:
            target = format(value.normalize(), "f")
            if form == Form.DECIMAL and "." not in target:
                target += ".0"
    if Fraction(target) != expected:
        raise ValueError("Lossy numeric representation")
    return target


def numbers() -> list[dict]:
    """Cross four operand widths and two operations within each representation."""
    rules = {
        Form.INTEGER: "an integer",
        Form.DECIMAL: "a decimal with no unnecessary trailing zeros, retaining at least one fractional digit",
        Form.FRACTION: "a reduced fraction in numerator/denominator form",
        Form.SCIENTIFIC: (
            "normalized scientific notation with a decimal mantissa and lowercase e, omitting a positive exponent sign"
        ),
    }
    rng = random.Random(SEED)
    rows = []
    for form, rule in rules.items():
        for width in WIDTHS:
            for op in ("+", "*"):
                left, right = operands(rng, width, form)
                question = f"Compute ({left}) {op} ({right}) exactly. Give the final result as {rule}."
                rows.append(dict(family="numerical", form=form, question=question, target=solve(left, right, op, form)))
    rng.shuffle(rows)
    return rows


def order(text: str) -> bytes:
    return hashlib.sha256(("transfer172/v1/" + text).encode()).digest()


def knowledge(sources: dict[str, list[dict]], previous: list[dict], held: list[dict]) -> list[dict]:
    """Exclude previous science items before changing the instructions or balancing labels."""
    reserved = {release_worked.pattern(row["question"]) for row in previous}
    training, reconstructed = hardmix_format.choices(sources, reserved)
    if reconstructed != [
        {k: row[k] for k in ("subject", "question", "target")} for row in held if row["subject"] in breadth.CHOICE
    ]:
        raise ValueError("Hardmix split drift")
    blocked = {
        release_worked.pattern(row["question"].rsplit("\n", 1)[0])
        for row in previous + held
        if row["subject"] == "science"
    }
    blocked.update(release_worked.pattern(item.stem.split("\nIs option ")[0]) for item in training)
    counts = Counter()
    rows = []
    for row in sorted(sources["science"], key=lambda r: order(r["question"])):
        pair = breadth.question_target("science", row)
        if pair is None:
            continue
        prompt, answer = pair
        stem = prompt.rsplit("\n", 1)[0]
        if release_worked.pattern(stem) in blocked or "<|" in stem or counts[answer] >= PER_LABEL:
            continue
        options = row["choices"]["text"]
        if len({s.strip().casefold() for s in options}) != 4 or any(not s.strip() for s in options):
            continue
        title = row["question"].strip()
        choices = stem.removeprefix(title + "\n")
        question = f"Question:\n{title}\nOptions:\n{choices}\nAnswer: Let's think step by step."
        rows.append(dict(family="knowledge", form="ABCD", question=question, target=answer))
        counts[answer] += 1
    if counts != Counter({key: PER_LABEL for key in "ABCD"}):
        raise ValueError("Insufficient disjoint science items")
    return rows


def options(row: dict, index: int) -> dict:
    """Create a label-free request with the common seeded practice settings."""
    request = release_practice.request_options({"family": "gsm", "question": row["question"]}, index)
    request["seed"] = SEED + index
    request["chat_template_kwargs"] = {} if row["family"] == "numerical" else {"enable_thinking": True}
    return request


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.argument("math_test", type=click.Path(path_type=Path))
@click.argument("gsm_test", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--tokenizer", type=click.Path(path_type=Path), default="scratch/tokenizer")
def prepare(directory: Path, math_test: Path, gsm_test: Path, output: Path, tokenizer: Path):
    base = directory / "breadth"
    previous = json.loads(breadth.checked(base / "panel.json", breadth_report.PANEL_SHA).read_bytes())
    held = hardmix_monitor.panel(directory / "hardmix")
    sources = breadth.unique_sources(base, directory / "practice", math_test, gsm_test)
    rows = numbers() + knowledge(sources, previous, held)
    write_panel(rows, tokenizer, output)


def write_panel(rows: list[dict], tokenizer: Path, output: Path) -> None:
    """Keep private labels separate from the seeded request packet and rendered prompt IDs."""
    for name, pin in (
        ("tokenizer.json", practice_report.TOKENIZER_SHA),
        ("tokenizer_config.json", hardmix.CONFIG_SHA),
        ("chat_template.jinja", hardmix.CHAT_SHA),
    ):
        breadth.checked(tokenizer / name, pin)
    tok = load_tokenizer(str(tokenizer))
    requests = [options(row, i) for i, row in enumerate(rows)]
    ids = [
        tok.apply_chat_template(
            r["messages"], tokenize=True, add_generation_prompt=True, return_dict=False, **r["chat_template_kwargs"]
        )
        for r in requests
    ]
    if len(set(map(tuple, ids))) != len(rows) or max(map(len, ids)) + release_practice.MAX_TOKENS > 65536:
        raise ValueError("Duplicate or overlong rendered prompt")
    packet = dict(options=requests, groups=Counter(row["family"] for row in rows))
    output.mkdir(mode=0o700)
    for name, data in (("panel", rows), ("requests", packet), ("prompt_ids", ids)):
        raw = json.dumps(data).encode()
        with (output / f"{name}.json").open("xb") as stream:
            stream.write(raw)
        click.echo(f"{name} {len(rows)} {hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    prepare()
