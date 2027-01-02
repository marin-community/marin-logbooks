# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare exact, reduced-fraction training examples separately from the transfer diagnostic."""

import hashlib
import json
import random
import re
from collections import Counter
from fractions import Fraction
from math import gcd
from pathlib import Path

import click
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.tokenizers import MarinTokenizer, load_tokenizer

from . import breadth, release_native, transfer_collect, transfer_single
from .transfer_single import Form

SEED = 172010800
PER_CELL = 16
PROMPTS = (
    "Evaluate {expr}. Give a reduced fraction as numerator/denominator.",
    "Simplify {expr}. Write the exact answer as a/b in lowest terms.",
    "Find the value of {expr}. Return a simplified fraction using a slash.",
    "Calculate {expr}. Use the form p/q with relatively prime integers.",
)


def derivation(left: str, operation: str, right: str) -> tuple[str, str, int]:
    """Cross-check integer products and reduction with the independent rational solver."""
    a, b = map(int, left.split("/"))
    c, d = map(int, right.split("/"))
    if operation == "+":
        numerator = a * d + b * c
        calculation = f"{a}*{d}+{b}*{c}={a*d}+{b*c}={numerator}"
    elif operation == "*":
        numerator = a * c
        calculation = f"{a}*{c}={numerator}"
    else:
        raise ValueError("Expected addition or multiplication")
    denominator = b * d
    factor = gcd(numerator, denominator)
    target = f"{numerator//factor}/{denominator//factor}"
    if transfer_single.solve(left, right, operation, Form.FRACTION) != target:
        raise ValueError("Rational verification failed")
    work = f"Numerator {calculation}. Denominator {b}*{d}={denominator}. GCD {factor}."
    return work, target, factor


def examples() -> list[dict]:
    """Balance operation, width, whether reduction is needed and instruction wording."""
    rng = random.Random(SEED)
    excluded = {
        Fraction(text)
        for item in transfer_single.numbers()
        if item["form"] == Form.FRACTION
        for text in re.findall(r"\d+/\d+", item["question"] + " " + item["target"])
    }
    rows = []
    for width in transfer_single.WIDTHS:
        for op in ("+", "*"):
            counts = Counter()
            for _ in range(1000):
                left, right = transfer_single.operands(rng, width, Form.FRACTION)
                values = {Fraction(left), Fraction(right)}
                if len(values) < 2 or values & excluded:
                    continue
                work, target, factor = derivation(left, op, right)
                cell = factor > 1
                if counts[cell] == PER_CELL or Fraction(target) in excluded | values:
                    continue
                question = PROMPTS[counts[cell] % len(PROMPTS)].format(expr=f"({left}) {op} ({right})")
                rows.append(
                    {
                        "messages": [
                            {"role": "user", "content": question},
                            {"role": "assistant", "reasoning_content": work, "content": target},
                        ],
                        "chat_template_kwargs": {"enable_thinking": True},
                    }
                )
                excluded.update(values | {Fraction(target)})
                counts[cell] += 1
                if sum(counts.values()) == 2 * PER_CELL:
                    break
            else:
                raise ValueError("Insufficient distinct fraction examples")
    rng.shuffle(rows)
    return rows


def validate(rows: list[dict], tokenizer: MarinTokenizer) -> dict:
    """Verify that preprocessing supervises precisely the generation suffix on every row."""
    fmt = ChatLmDatasetFormat(messages_field="messages", mask_user_turns=True)
    samples = fmt.build_preprocessor(tokenizer)(rows)
    lengths = []
    for row, sample in zip(rows, samples, strict=True):
        user, reply = row["messages"]
        prefix = tokenizer.apply_chat_template([user], tokenize=True, add_generation_prompt=True, return_dict=False)
        ids = sample["input_ids"].tolist()
        suffix = ids[len(prefix) :]
        if ids[: len(prefix)] != prefix or sample["assistant_masks"].tolist() != [0] * len(prefix) + [1] * len(suffix):
            raise ValueError("Prompt or supervision drift")
        spans = release_native.spans(suffix, "algebra")
        if not spans or [tokenizer.decode(span) for span in spans] != [reply["reasoning_content"], reply["content"]]:
            raise ValueError("Reasoning or final answer changed")
        lengths.append(len(suffix))
    return {"examples": len(lengths), "supervised": sum(lengths), "max_reply": max(lengths)}


@click.command()
@click.argument("tokenizer", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path))
def prepare(tokenizer: Path, output: Path):
    for name, digest in transfer_collect.TOKENIZER.items():
        breadth.checked(tokenizer / name, digest)
    rows = examples()
    stats = validate(rows, load_tokenizer(str(tokenizer)))
    raw = b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in rows)
    with output.open("xb") as stream:
        stream.write(raw)
    click.echo(json.dumps({**stats, "sha256": hashlib.sha256(raw).hexdigest()}))


if __name__ == "__main__":
    prepare()
