# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the paired direct-format intervention and monitor for Hardmix."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import click
from levanter.tokenizers import load_tokenizer

from . import breadth, breadth_report, compact_sft, hardmix, practice_report, release_worked

MATH_SHA = "934acafa028a6f4ab0643574d9cd14afd129e1f52117ef642125514fc2ad369e"
MONITOR_SHA = "6e484ccaa288f8735e065f82623f017da2d775cde7751dea083c93a36a923b08"
SEED = 1720102
HELD = 64
LETTERS = "ABCD"
PER_LABEL = 16
SLOTS = 2 * len(LETTERS) * PER_LABEL


@dataclass(frozen=True)
class Direct:
    stem: str
    label: str
    sentence: str
    instruction: str


def pair(stem: str, answer: str, index: int) -> Direct:
    """Balance letters and binary labels within each correct option stratum."""
    if index < PER_LABEL:
        return Direct(stem, answer, f"Option {answer} is correct.", "Reply with one letter only.")
    offset = index - PER_LABEL
    correct = offset % 2 == 0
    pos = LETTERS.index(answer)
    alternative = LETTERS[(pos + 1 + (offset // 2) % 3) % 4]
    query = answer if correct else alternative
    verdict = "Yes" if correct else "No"
    adjective = "correct" if correct else "incorrect"
    return Direct(
        f"{stem}\nIs option {query} correct?",
        verdict.lower(),
        f"{verdict}, option {query} is {adjective}.",
        "Reply with yes or no only.",
    )


def choices(sources: dict[str, list[dict]], reserved: set[str]) -> tuple[list[Direct], list[dict]]:
    """Keep each underlying question in only one partition, including derived yes/no requests."""
    training = []
    held = []
    counts = Counter()
    for subject in breadth.CHOICE:
        pool = []
        for row in sources[subject]:
            item = breadth.question_target(subject, row)
            if item is None:
                continue
            question, answer = item
            if release_worked.pattern(question) in reserved or "<|" in question:
                continue
            pool.append((question, answer))
        pool.sort(key=lambda item: hardmix.order(item[0]))
        if len(pool) < HELD:
            raise ValueError(f"Insufficient monitor entries for {subject}")
        held.extend(dict(subject=subject, question=q, target=a) for q, a in pool[:HELD])
        if subject != "science":
            continue
        for question, answer in pool[HELD:]:
            if counts[answer] >= 2 * PER_LABEL:
                continue
            stem = question.rsplit("\n", 1)[0]
            training.append(pair(stem, answer, counts[answer]))
            counts[answer] += 1
    if len(training) != SLOTS:
        raise ValueError("Insufficient stratified ARC training sources")
    return training, held


def chat(item: Direct, instruction: str, answer: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": item.stem + "\n" + instruction},
            {"role": "assistant", "content": answer},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def mixes(math: list[dict], training: list[Direct]) -> dict[str, list[dict]]:
    """Use one common permutation for both arms."""
    order = list(range(len(math) + len(training)))
    random.Random(SEED).shuffle(order)
    sentence = math + [chat(r, "Give the answer in one complete sentence.", r.sentence) for r in training]
    literal = math + [chat(r, r.instruction, r.label) for r in training]
    return {name: [rows[i] for i in order] for name, rows in (("sentence", sentence), ("literal", literal))}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.argument("practice", type=click.Path(path_type=Path))
@click.argument("math_test", type=click.Path(path_type=Path))
@click.argument("gsm_test", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--tokenizer", type=click.Path(path_type=Path), default="scratch/tokenizer")
def prepare(directory: Path, practice: Path, math_test: Path, gsm_test: Path, output: Path, tokenizer: Path):
    for name, pin in [
        ("tokenizer.json", practice_report.TOKENIZER_SHA),
        ("tokenizer_config.json", hardmix.CONFIG_SHA),
        ("chat_template.jinja", hardmix.CHAT_SHA),
    ]:
        breadth.checked(tokenizer / name, pin)
    tok = load_tokenizer(str(tokenizer))
    math = list(map(json.loads, breadth.checked(output / "math.jsonl", MATH_SHA).read_bytes().splitlines()))
    monitor = json.loads(breadth.checked(output / "monitor.json", MONITOR_SHA).read_bytes())
    previous = json.loads(breadth.checked(directory / "panel.json", breadth_report.PANEL_SHA).read_bytes())
    reserved = {release_worked.pattern(row["question"]) for row in previous}
    sources = breadth.unique_sources(directory, practice, math_test, gsm_test)
    direct, held = choices(sources, reserved)
    monitor.extend(held)
    keys = [release_worked.pattern(r["question"]) for r in monitor]
    if len(keys) != len(set(keys)) or set(keys) & reserved:
        raise ValueError("Overlapping monitor prompts")
    payloads = {"held.json": json.dumps(monitor).encode()}
    stats = {"monitor": len(monitor), "monitor_sha": hashlib.sha256(payloads["held.json"]).hexdigest()}
    for name, rows in mixes(math, direct).items():
        train = {release_worked.pattern(r["messages"][0]["content"]) for r in rows}
        if len(train) != len(rows) or train.intersection(keys) or train & reserved:
            raise ValueError("Overlapping training prompts")
        for r in rows:
            kwargs = r["chat_template_kwargs"]
            messages = r["messages"]
            prefix = tok.apply_chat_template(
                messages[:1], add_generation_prompt=True, tokenize=True, return_dict=False, **kwargs
            )
            full = tok.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
            if full[: len(prefix)] != prefix:
                raise ValueError("Generation prefix mismatch")
        raw = b"".join((json.dumps(r) + "\n").encode() for r in rows)
        digest = hashlib.sha256(raw).hexdigest()
        stats[name] = compact_sft.render_stats(
            release_worked.preset(digest).recipe, rows, ".", str(tokenizer), tok, digest, name
        )
        payloads[name + ".jsonl"] = raw
    for name, data in payloads.items():
        with (output / name).open("xb") as stream:
            stream.write(data)
    click.echo(json.dumps(stats))


if __name__ == "__main__":
    prepare()
