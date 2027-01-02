# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline paired practice scores from private first completions."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import click
from tokenizers import Tokenizer
from verifyit.modes.grade_math import grade_math_text_candidate
from verifyit.spec import MathSpec

from . import gsm_transfer, release_practice
from .release_meter import END_THINK, Usage

TOKENIZER_SHA = "6a61ca2105a54e9984169b409581f31cc50330d1b47104af13c221b05e462e45"


@dataclass(frozen=True)
class Result:
    correct: bool
    empty: bool
    prompt_tokens: int
    usage: Usage


def grade(row: dict, index: int, answer: str) -> bool:
    if not answer:
        return False
    if row["family"] == "algebra":
        return grade_math_text_candidate(MathSpec(expected=row["target"]), answer).reward == 1
    case = gsm_transfer.GsmCase(str(index), index, row["question"], row["target"])
    return bool(gsm_transfer.grade(case, answer, "stop")["native_flexible_correct"])


def score_output(
    row: dict,
    index: int,
    tokens: list[int],
    prompt_tokens: int,
    count: Usage,
    tokenizer: Tokenizer,
    thinking: bool,
    score: Callable[[dict, int, str], bool],
) -> Result:
    """Apply the practice grader to an entire measured or reconstructed output."""
    if thinking and END_THINK in tokens:
        tokens = tokens[len(tokens) - tokens[::-1].index(END_THINK) :]
    answer = "" if count.unclosed else tokenizer.decode(tokens, skip_special_tokens=True).strip()
    correct = not count.cutoffs and score(row, index, answer)
    return Result(correct, not answer, prompt_tokens, count)


def read_arm(
    root: Path,
    panel: list[dict],
    tokenizer: Tokenizer,
    *,
    request_options: Callable[[dict, int], dict] = release_practice.request_options,
    score: Callable[[dict, int, str], bool] = grade,
    size: int = release_practice.ITEMS,
) -> list[Result]:
    """Verify request identities, counters and completion records before comparison."""
    meta = json.loads((root / "started.json").read_bytes())
    results = []
    if size <= 0 or len(panel) % size:
        raise ValueError("Incomplete counter window")
    for index, row in enumerate(panel):
        record = json.loads((root / f"{index}.json").read_bytes())
        claim = json.loads((root / f"{index}.claim").read_bytes())
        options = request_options(row, index)
        identity = {"index": index, "model": meta["model"], "request": release_practice.request_hash(options)}
        response = record.pop("response")
        if record != identity or claim != identity or response["model"] != meta["model"]:
            raise ValueError(f"Wrong request or model at position {index}")
        count = release_practice.usage(response)
        tokens = response["choices"][0]["token_ids"]
        results.append(
            score_output(
                row,
                index,
                tokens,
                response["usage"]["prompt_tokens"],
                count,
                tokenizer,
                options["chat_template_kwargs"]["enable_thinking"],
                score,
            )
        )
        if (index + 1) % size == 0:
            metrics = json.loads((root / (row["family"] + ".json")).read_bytes())
            totals = release_practice.verify_counts(
                metrics["before"], metrics["after"], [r.usage for r in results[-size:]]
            )
            if totals != metrics["totals"]:
                raise ValueError("Stored totals disagree with saved token IDs")
    return results


def summary(rows: list[Result]) -> dict:
    counts = [row.usage for row in rows]
    return {
        "correct": sum(row.correct for row in rows),
        "empty": sum(row.empty for row in rows),
        "cutoffs": sum(c.cutoffs for c in counts),
        "unclosed": sum(c.unclosed for c in counts),
        "malformed": sum(c.malformed for c in counts),
        "with_reasoning": sum(c.with_reasoning for c in counts),
        "generated": sum(c.generated for c in counts),
        "reasoning": None if any(c.malformed for c in counts) else sum(c.reasoning for c in counts),
    }


def paired(left: list[Result], right: list[Result]) -> dict:
    """Include failures in the total and report joint successes separately."""
    if [r.prompt_tokens for r in left] != [r.prompt_tokens for r in right]:
        raise ValueError("Mismatched prompt lengths")
    return paired_results(left, right)


def paired_results(left: list[Result], right: list[Result]) -> dict:
    """Summarize pairs whose question alignment has already been verified."""
    pairs = list(zip(left, right, strict=True))
    joint = [(a, b) for a, b in pairs if a.correct and b.correct]
    return {
        "n": len(pairs),
        "release": summary(left),
        "worked": summary(right),
        "gained": sum(b.correct and not a.correct for a, b in pairs),
        "lost": sum(a.correct and not b.correct for a, b in pairs),
        "joint_release": summary([a for a, _ in joint]),
        "joint_worked": summary([b for _, b in joint]),
    }


@click.command()
@click.argument("panel", type=click.Path(path_type=Path, exists=True))
@click.argument("release", type=click.Path(path_type=Path, exists=True))
@click.argument("worked", type=click.Path(path_type=Path, exists=True))
@click.option("--tokenizer", type=click.Path(path_type=Path, exists=True), default="scratch/tokenizer/tokenizer.json")
def report(panel: Path, release: Path, worked: Path, tokenizer: Path):
    raw = panel.read_bytes()
    release_practice.prompts(raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    if (
        json.loads((release / "started.json").read_bytes())["model"]
        == json.loads((worked / "started.json").read_bytes())["model"]
    ):
        raise ValueError("Expected distinct models")
    tok = Tokenizer.from_file(str(tokenizer))
    left = read_arm(release, rows, tok)
    right = read_arm(worked, rows, tok)
    n = release_practice.ITEMS
    click.echo(
        json.dumps(
            {"algebra": paired(left[:n], right[:n]), "gsm": paired(left[n:], right[n:]), "all": paired(left, right)}
        )
    )


if __name__ == "__main__":
    report()
