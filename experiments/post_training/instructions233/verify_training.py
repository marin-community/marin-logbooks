# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check every teacher row against the release prefix and supervise only its final reply."""

import hashlib
import json
from pathlib import Path

import click
from transformers import AutoTokenizer

from experiments.post_training.instructions233 import collect, train

CONTEXT = 3072

# Earlier replies are plain acknowledgements. Keep their full text in the context with no loss.
TEMPLATE = train.TEMPLATE.replace(
    "{%- if message.role == 'assistant' -%}",
    """{%- if message.role == 'assistant' and not loop.last -%}
    {{- (text(content) | trim) ~ '<|eot_id|>' -}}
  {%- elif message.role == 'assistant' -%}""",
)


@click.command()
@click.argument("path", type=click.Path(path_type=Path, exists=True))
def main(path: Path):
    name, revision = collect.MODELS["snowball"].split("@")
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    data = path.read_bytes()
    lengths = []
    supervised = 0
    seen = set()
    for line in data.splitlines():
        row = json.loads(line)["messages"]
        inputs = row[:-1]
        if not row[-1]["reasoning_content"] or not row[-1]["content"]:
            raise ValueError("Incomplete demonstration")
        prefix = tokenizer.apply_chat_template(
            inputs, enable_thinking=True, add_generation_prompt=True, return_dict=True
        )["input_ids"]
        if tuple(prefix) in seen:
            raise ValueError("Duplicate training conversation")
        seen.add(tuple(prefix))
        encoded = tokenizer.apply_chat_template(
            row, chat_template=TEMPLATE, return_dict=True, return_assistant_tokens_mask=True
        )
        ids, mask = encoded["input_ids"], encoded["assistant_masks"]
        if ids[: len(prefix)] != prefix or not len(prefix) < len(ids) < CONTEXT:
            raise ValueError("Prompt mismatch or example outside the training context")
        if any(mask[: len(prefix)]) or not all(mask[len(prefix) :]):
            raise ValueError("Expected supervision only on the complete final reply")
        lengths.append(len(ids))
        supervised += sum(mask)
    click.echo(
        dict(
            sha256=hashlib.sha256(data).hexdigest(),
            rows=len(lengths),
            longest=max(lengths),
            total=sum(lengths),
            supervised=supervised,
        )
    )


if __name__ == "__main__":
    main()
