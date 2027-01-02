# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Prepare a shared math block and a disjoint monitor for the Snowball format experiment."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import click
from levanter.tokenizers import load_tokenizer
from verifyit.grade import InvalidTask

from . import breadth, breadth_report, compact_sft, practice_report, release_native, release_worked

CHAT_SHA = "b3f20bc21498407f2815dd1a6c26150192926ccf04f6324ca40a1209bff7d1de"
CONFIG_SHA = "7c11be094d34bd4bb5cf704584fb71b1164220bcfcc5963321bc6ec03d7ec853"
QUOTAS = {"Level 4": (32, 64), "Level 5": (32, 96), "gsm": (64, 160)}
MAX_REPLY = 512


def order(question: str) -> bytes:
    return hashlib.sha256(("hardmix172/v1/" + question).encode()).digest()


def final_text(example: release_worked.Example, subject: str) -> str:
    if subject == "gsm":
        return f"{example.derivation}\nThe answer is {example.answer}."
    return r"\boxed{" + example.answer + "}"


def reference_valid(example: release_worked.Example, subject: str) -> bool:
    """Reject ungradable reference labels before reserving a monitor."""
    text = final_text(example, subject)
    row = {"subject": subject, "question": example.question, "target": example.answer}
    try:
        return breadth_report.grade(row, 0, text)
    except InvalidTask:
        return False


def split_pool(
    rows: list[dict], subject: str, reserved: set[str]
) -> dict[str, tuple[list[release_worked.Example], list[release_worked.Example]]]:
    """Reserve a fixed monitor before considering response length or rendering."""
    direct = subject == "gsm"
    pools: dict[str, list[release_worked.Example]] = {k: [] for k in QUOTAS if (k == "gsm") == direct}
    for row in rows:
        level = "gsm" if direct else row["level"]
        if level not in pools:
            continue
        example = release_worked.gsm_example(row) if direct else release_worked.algebra_example(row)
        if not example or release_worked.pattern(example.question) in reserved:
            continue
        text = (example.question + example.derivation + example.answer).casefold()
        if any(tag in text for tag in ("<|", "[asy]", "<think>", "</think>")):
            continue
        if reference_valid(example, subject):
            pools[level].append(example)
    result = {}
    for level, pool in pools.items():
        held, count = QUOTAS[level]
        if len(pool) < held + count:
            raise ValueError(f"Insufficient examples in {subject} {level}")
        pool.sort(key=lambda example: order(example.question))
        result[level] = pool[:held], pool[held:]
    return result


def training_row(example: release_worked.Example, subject: str, tok) -> tuple[dict, int] | None:
    """Require an unchanged generation prefix, correct token boundaries and a passing final answer."""
    item = {"subject": subject, "question": example.question}
    prompt = breadth.options(item, 0)["messages"]
    thinking = subject != "gsm"
    reply = {"role": "assistant"}
    if thinking:
        reply["reasoning_content"] = example.derivation
    reply["content"] = final_text(example, subject)
    kwargs = {"enable_thinking": thinking}
    messages = [*prompt, reply]
    prefix = tok.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True, return_dict=False, **kwargs)
    ids = tok.apply_chat_template(messages, tokenize=True, return_dict=False, **kwargs)
    if ids[: len(prefix)] != prefix:
        raise ValueError("Training prefix differs from generation")
    tokens = ids[len(prefix) :]
    if len(ids) > release_worked.SEQUENCE_LENGTH or len(tokens) > MAX_REPLY:
        return None
    spans = release_native.spans(tokens, "algebra" if thinking else "gsm")
    if spans is None or any(i >= 128000 for span in spans for i in span):
        raise ValueError("Invalid reply boundaries")
    work, answer = (tok.decode(span, skip_special_tokens=False) for span in spans)
    if work != reply.get("reasoning_content", "") or answer != reply["content"]:
        raise ValueError("Reply does not round-trip")
    return {"messages": messages, "chat_template_kwargs": kwargs}, len(tokens)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.argument("practice", type=click.Path(path_type=Path))
@click.argument("math_test", type=click.Path(path_type=Path))
@click.argument("gsm_test", type=click.Path(path_type=Path))
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--tokenizer", type=click.Path(path_type=Path), default="scratch/tokenizer")
def prepare(directory: Path, practice: Path, math_test: Path, gsm_test: Path, output: Path, tokenizer: Path):
    for file, digest in [
        ("tokenizer.json", practice_report.TOKENIZER_SHA),
        ("tokenizer_config.json", CONFIG_SHA),
        ("chat_template.jinja", CHAT_SHA),
    ]:
        breadth.checked(tokenizer / file, digest)
    tok = load_tokenizer(str(tokenizer))
    panel = breadth.panel(directory, practice, math_test, gsm_test)
    if hashlib.sha256(json.dumps(panel).encode()).hexdigest() != breadth_report.PANEL_SHA:
        raise ValueError("Changed breadth selection")
    reserved = {release_worked.pattern(row["question"]) for row in panel}
    sources = breadth.unique_sources(directory, practice, math_test, gsm_test)
    training = []
    monitor = []
    counts = Counter()
    lengths = []
    keys = set()
    for subject in (*breadth.MATH[1:], "gsm"):
        for level, (held, pool) in split_pool(sources[subject], subject, reserved).items():
            monitor.extend(dict(subject=subject, level=level, question=e.question, target=e.answer) for e in held)
            target = QUOTAS[level][1]
            selected = 0
            for example in pool:
                result = training_row(example, subject, tok)
                if result is None:
                    continue
                counts[subject + " " + level] += 1
                if selected < target:
                    row, length = result
                    training.append(row)
                    lengths.append(length)
                    keys.add(release_worked.pattern(example.question))
                    selected += 1
            if selected != target:
                raise ValueError(f"Insufficient verified {subject} {level} rows: {selected}")
    held_keys = {release_worked.pattern(row["question"]) for row in monitor}
    if len(keys) != len(training) or len(held_keys) != len(monitor) or keys & held_keys or (keys | held_keys) & reserved:
        raise ValueError("Overlapping question templates")
    raw = b"".join((json.dumps(row) + "\n").encode() for row in training)
    digest = hashlib.sha256(raw).hexdigest()
    stats = compact_sft.render_stats(
        release_worked.preset(digest).recipe, training, ".", str(tokenizer), tok, digest, "hardmix"
    )
    if stats["supervised_tokens"] != sum(lengths):
        raise ValueError("Supervision differs from measured completion lengths")
    held_raw = json.dumps(monitor).encode()
    for name, data in [("math.jsonl", raw), ("monitor.json", held_raw)]:
        with (output / name).open("xb") as f:
            f.write(data)
    click.echo(
        json.dumps(
            dict(
                stats=stats,
                eligible=counts,
                max_reply=max(lengths),
                monitor=len(monitor),
                monitor_sha=hashlib.sha256(held_raw).hexdigest(),
            )
        )
    )


if __name__ == "__main__":
    prepare()
