# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze a training-only panel and token-level intervention for early finishing."""

import hashlib
import json
from collections import Counter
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
from .release_meter import END_THINK, START_THINK

SEED = 172010300
QUOTAS = {"Level 4": 12, "Level 5": 20}
BUDGET = 1024
RESUME_SEED = 172010500


def select(sources: dict[str, list[dict]], excluded: set[str]) -> list[dict]:
    """Sample by question hash after excluding prior questions and ungradable labels."""
    rows = []
    for subject in breadth.MATH[1:]:
        for level, size in QUOTAS.items():
            candidates = [row for row in sources[subject] if row["level"] == level]
            candidates.sort(key=lambda row: hashlib.sha256(("finish172/v1/" + row["problem"].strip()).encode()).digest())
            selected = 0
            for row in candidates:
                if release_worked.pattern(row["problem"]) in excluded:
                    continue
                item = release_worked.algebra_example(row)
                if not item or any(
                    tag in (item.question + item.derivation + item.answer).casefold()
                    for tag in ("<|", "[asy]", "<think>", "</think>")
                ):
                    continue
                if not hardmix.reference_valid(item, subject):
                    continue
                rows.append(dict(subject=subject, level=level, question=item.question, target=item.answer))
                selected += 1
                if selected == size:
                    break
            if selected != size:
                raise ValueError(f"Insufficient fresh questions for {subject} {level}")
    if len({release_worked.pattern(row["question"]) for row in rows}) != len(rows):
        raise ValueError("Repeated early-finish template")
    return rows


def packet(rows: list[dict]) -> dict:
    """Send the same question and seed in thinking and direct modes, without labels."""
    options = []
    groups = Counter()
    for mode in ("native", "direct"):
        for i, row in enumerate(rows):
            request = breadth.options(row, i)
            options.append({**request, "chat_template_kwargs": {"enable_thinking": mode == "native"}, "seed": SEED + i})
            groups[f"{mode}-{row['subject']}"] += 1
    return dict(options=options, groups=groups)


def intervened_prefix(tokens: list[int]) -> list[int] | None:
    """Insert a close after the fixed reasoning budget. Keep early finishes unchanged."""
    prefix = tokens[: BUDGET + 1]
    if not prefix or prefix[0] != START_THINK:
        raise ValueError("Expected one leading reasoning marker")
    if END_THINK in prefix:
        return None
    if len(prefix) <= BUDGET or START_THINK in prefix[1:]:
        raise ValueError("Incomplete or nested reasoning prefix")
    return [*prefix, END_THINK]


def continuation_options(prompt: list[int], prefix: list[int], index: int) -> dict:
    """Allocate the unused part of the original output budget to a fresh suffix."""
    return {
        "prompt": [*prompt, *prefix],
        "add_special_tokens": False,
        "max_tokens": release_practice.MAX_TOKENS - len(prefix),
        "temperature": 1.0,
        "top_p": 1.0,
        "return_token_ids": True,
        "seed": RESUME_SEED + index,
    }


def continuations(directory: Path) -> dict:
    """Build paired suffix requests from verified native records in subject order."""
    rows = json.loads((directory / "panel.json").read_bytes())
    prompts = json.loads((directory / "prompt_ids.json").read_bytes())
    requests = packet(rows)["options"]
    options = []
    indices = []
    groups = Counter()
    for i, row in enumerate(rows):
        record = json.loads((directory / "release" / f"{i}.json").read_bytes())
        if record["index"] != i or record["request"] != release_practice.request_hash(requests[i]):
            raise ValueError("Changed source request")
        response = record["response"]
        if response["prompt_token_ids"] != prompts[i]:
            raise ValueError("Changed source prompt")
        prefix = intervened_prefix(response["choices"][0]["token_ids"])
        if prefix is None:
            continue
        for retained in (prefix[:-1], prefix):
            options.append(continuation_options(prompts[i], retained, i))
            indices.append(i)
            groups[row["subject"]] += 1
    return dict(options=options, groups=groups, indices=indices)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.argument("practice", type=click.Path(path_type=Path))
@click.argument("math_test", type=click.Path(path_type=Path))
@click.argument("gsm_test", type=click.Path(path_type=Path))
@click.argument("previous", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--tokenizer", type=click.Path(path_type=Path), default="scratch/tokenizer")
def prepare(
    directory: Path, practice: Path, math_test: Path, gsm_test: Path, previous: Path, output: Path, tokenizer: Path
):
    old = json.loads(breadth.checked(directory / "panel.json", breadth_report.PANEL_SHA).read_bytes())
    excluded = {release_worked.pattern(r["question"]) for r in old + hardmix_monitor.panel(previous)}
    suffix = release_practice.request_options(dict(family="algebra", question=""), 0)["messages"][0]["content"]
    for line in breadth.checked(previous / "math.jsonl", hardmix_format.MATH_SHA).read_bytes().splitlines():
        question = json.loads(line)["messages"][0]["content"].removesuffix(suffix)
        excluded.add(release_worked.pattern(question))
    rows = select(breadth.unique_sources(directory, practice, math_test, gsm_test), excluded)
    requests = packet(rows)
    for name, digest in (
        ("tokenizer.json", practice_report.TOKENIZER_SHA),
        ("tokenizer_config.json", hardmix.CONFIG_SHA),
        ("chat_template.jinja", hardmix.CHAT_SHA),
    ):
        breadth.checked(tokenizer / name, digest)
    tok = load_tokenizer(str(tokenizer))
    for marker, index in (("<|start_think|>", START_THINK), ("<|end_think|>", END_THINK)):
        if tok.encode(marker, add_special_tokens=False) != [index]:
            raise ValueError("Reasoning marker token mismatch")
    ids = [
        tok.apply_chat_template(
            r["messages"], tokenize=True, add_generation_prompt=True, return_dict=False, **r["chat_template_kwargs"]
        )
        for r in requests["options"]
    ]
    if len(set(map(tuple, ids))) != len(ids) or any(START_THINK in x or END_THINK in x for x in ids):
        raise ValueError("Duplicate prompts or unexpected reasoning boundaries")
    for name, data in (("panel.json", rows), ("requests.json", requests), ("prompt_ids.json", ids)):
        raw = json.dumps(data).encode()
        with (output / name).open("xb") as f:
            f.write(raw)
        click.echo(f"{name} {hashlib.sha256(raw).hexdigest()}")
    click.echo(dict(requests["groups"]))


if __name__ == "__main__":
    prepare()
