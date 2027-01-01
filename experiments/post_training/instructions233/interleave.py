# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Interleave verified text tasks and executed commands. Audit Levanter masks against served inputs."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import click
from levanter.data.text.formats import ChatProcessor
from levanter.tokenizers import load_tokenizer

from experiments.post_training.instructions233 import collect, verify_training

LAST_ONLY = verify_training.TEMPLATE.removeprefix("{%- set enable_thinking = true -%}")
TEMPLATE = LAST_ONLY.replace("and not loop.last", "and enable_thinking and not loop.last")


def combine(teacher: Path, shell: Path) -> list[dict]:
    """Use the thinking header for workshop replies and direct answers for actions."""
    rows = []
    for text, commands in zip(teacher.read_bytes().splitlines(), shell.read_bytes().splitlines(), strict=True):
        for line, thinking in [(text, True), (commands, False)]:
            sample = json.loads(line)
            messages = sample["messages"]
            if any(m["role"] == "tool" for m in messages) == thinking:
                raise ValueError("Unexpected tool history")
            rows.append(dict(messages=messages, chat_template_kwargs=dict(enable_thinking=thinking)))
    return rows


def audit(rows: list[dict], template: str = TEMPLATE) -> dict:
    """Verify every supervised action boundary against the release's own chat template."""
    tokenizer = load_tokenizer(collect.MODELS["snowball"])
    served = tokenizer.as_hf_tokenizer()
    processor = ChatProcessor(tokenizer, chat_template=template)
    counts = Counter()
    longest = 0
    for start in range(0, len(rows), 16):
        group = rows[start : start + 16]
        encoded = processor(group)
        for original, tokens in zip(group, encoded, strict=True):
            messages = original["messages"]
            thinking = original["chat_template_kwargs"]["enable_thinking"]
            ids = list(tokens["input_ids"])
            longest = max(longest, len(ids))
            mask = list(tokens["assistant_masks"])
            active = [i for i, v in enumerate(mask) if v and (i == 0 or not mask[i - 1])]
            expected = (
                [len(messages) - 1]
                if thinking or template == LAST_ONLY
                else [i for i, m in enumerate(messages) if m["role"] == "assistant"]
            )
            for position, index in zip(active, expected, strict=True):
                prefix = served.apply_chat_template(
                    messages[:index], enable_thinking=thinking, add_generation_prompt=True, return_dict=True
                )["input_ids"]
                if prefix != ids[:position]:
                    raise ValueError("Training prefix differs from inference")
            if len(ids) >= verify_training.CONTEXT or not mask[-1]:
                raise ValueError("Unfinished example or sequence too long")
            label = "text" if thinking else "actions"
            if template == LAST_ONLY:
                label = "reviews"
                if not all(mask[active[0] :]):
                    raise ValueError("Incomplete review supervision")
            counts[label + "_spans"] += len(active)
            counts[label + "_tokens"] += int(sum(mask))
    return dict(longest=longest, **counts)


@click.command()
@click.argument("teacher", type=click.Path(path_type=Path, exists=True))
@click.argument("shell", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path))
def main(teacher: Path, shell: Path, output: Path):
    if output.parent.stat().st_mode & 0o077:
        raise ValueError("Use a private directory")
    rows = combine(teacher, shell)
    summary = audit(rows)
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    with output.open("xb") as out:
        output.chmod(0o600)
        out.write(data)
    click.echo(dict(rows=len(rows), sha256=hashlib.sha256(data).hexdigest(), **summary))


if __name__ == "__main__":
    main()
