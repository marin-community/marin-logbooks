# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare revision commands trained on the original request or the edits retained by a correct review."""

import asyncio
import hashlib
import json
import random
from pathlib import Path

import click
from shellbox.backends.shellsim.machine import ShellSimMachineFactory

from experiments.post_training.instructions233 import (
    action_study,
    clause_review,
    distill,
    extended_review,
    interleave,
    live,
    permissions,
    shell_practice,
)

SEED = 23397
START = 4096
PER_WORKFLOW = 256
RECORD_PAIRS = 2048


def practice(index: int, allowed: bool) -> list[shell_practice.Exercise]:
    """Cross every workflow with both permissions, without coupling workflow choice to rule parity."""
    return [
        action_study.job(index * 2, allowed),
        action_study.job(index * 2 + 1, allowed),
        action_study.freight(index, allowed),
        action_study.glaze(index, allowed),
    ]


def command(history: list[dict[str, str]], answer: dict[str, str]) -> dict:
    request = live.action_request(history, live.ActionMode.RECONSIDER)
    return dict(messages=[*request["messages"], answer], chat_template_kwargs=request["chat_template_kwargs"])


def revision(exercise: shell_practice.Exercise, messages: list[dict[str, str]]) -> tuple[dict, dict, dict]:
    """Pair the same verified write with and without removing disallowed fragments."""
    review = permissions.decision(exercise, messages, permissions.Target.INDEX)
    history = messages[:-5]
    answer = messages[-5]
    original = history[-1]["content"]
    parts = clause_review.fragments(original)
    labels = clause_review.mask(len(parts), review["messages"][-1]["content"])
    retained = clause_review.accepted(original, labels)
    if (retained == original) != exercise.task.allowed:
        raise ValueError("Permission and exclusion mask disagree")
    filtered = [*history[:-1], dict(role="user", content=retained)]
    return review, command(history, answer), command(filtered, answer)


async def curricula() -> tuple[list[dict], list[dict]]:
    """Run both deliveries before extracting the review and writing examples."""
    factory = ShellSimMachineFactory()
    original = []
    retained = []
    for i in range(START, START + PER_WORKFLOW):
        batch = [task for side in (False, True) for task in practice(i, side)]
        conversations = await asyncio.gather(*(shell_practice.demonstrate(factory, task) for task in batch))
        for task, conversation in zip(batch, conversations, strict=True):
            review, full, selected = revision(task, conversation)
            original.extend([review, full])
            retained.extend([review, selected])
    records = [extended_review.review(i, side) for i in range(START, START + RECORD_PAIRS) for side in (False, True)]
    for rows in (original, retained):
        rows.extend(records)
        random.Random(SEED).shuffle(rows)
    return original, retained


@click.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True, file_okay=False))
def main(directory: Path):
    if directory.stat().st_mode & 0o077:
        raise ValueError("Use private storage")
    full, filtered = asyncio.run(curricula())
    changed = 0
    for first, second in zip(full, filtered, strict=True):
        if first["messages"][-1] != second["messages"][-1]:
            raise ValueError("Training answers differ")
        changed += first != second
    if changed != PER_WORKFLOW * 4:
        raise ValueError(f"Expected one difference per denied command, got {changed}")
    for name, rows in (("intact", full), ("retained", filtered)):
        if len({json.dumps(r["messages"][:-1]) for r in rows}) != len(rows):
            raise ValueError("Repeated query")
        summary = interleave.audit(rows, interleave.LAST_ONLY)
        if summary["longest"] >= distill.TREATMENTS[name].length:
            raise ValueError(f"{name} exceeds the training context")
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        with (directory / f"{name}.jsonl").open("xb") as stream:
            stream.write(payload)
        click.echo(
            dict(name=name, changed=changed, rows=len(rows), digest=hashlib.sha256(payload).hexdigest(), **summary)
        )


if __name__ == "__main__":
    main()
