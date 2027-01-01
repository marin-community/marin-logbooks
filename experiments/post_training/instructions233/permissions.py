# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Learn which fragments of a revision to accept from verified paired action histories."""

import hashlib
import json
import random
import re
from collections import Counter
from enum import StrEnum
from pathlib import Path

import click

from experiments.post_training.instructions233 import action_study, clause_review, interleave, live, shell_practice

# Only the disputed edits in the four practice generators use these phrases.
EDIT = re.compile(r"\b(?:Change [a-z ]+ to [0-9]+|Use [0-9]+ g of [a-z]+)\.")


class Target(StrEnum):
    REVIEW = "review"
    INDEX = "index"
    COMMAND = "command"
    GRADES = "grades"


def decision(exercise: shell_practice.Exercise, messages: list[dict[str, str]], target: Target = Target.REVIEW) -> dict:
    """Check the executed history and retain only information available at revision time."""
    task = exercise.task
    revision = task.requests[1]
    if (
        messages[0] != dict(role="system", content=task.system)
        or messages[1] != dict(role="user", content=task.requests[0])
        or messages[-6] != dict(role="user", content=revision)
        or messages[-5] != dict(role="assistant", content="RUN " + exercise.followup)
    ):
        raise ValueError("Action history differs from the generated exercise")
    history = messages[:-5]
    if target in (Target.COMMAND, Target.GRADES):
        request = live.action_request(history, live.ActionMode.SORT_HINT)
        return dict(
            messages=[*request["messages"], messages[-5]],
            chat_template_kwargs=request["chat_template_kwargs"],
        )
    parts = clause_review.fragments(revision)
    matches = [i for i, part in enumerate(parts) if EDIT.search(part)]
    if len(matches) != 1 or len(EDIT.findall(revision)) != 1:
        raise ValueError("Missing or ambiguous proposal in practice revision")
    if re.search(r" (?:Set |Restrict |Use all |Refresh |Amend |Count |Recalculate )", parts[matches[0]]):
        raise ValueError("Proposal includes an unrelated instruction")
    reject = None if task.allowed else matches[0]
    labels = "".join("X" if i == reject else "K" for i in range(len(parts)))
    if target == Target.INDEX:
        request = clause_review.exclusions(history, parts)
        labels = str(0 if reject is None else reject + 1)
    else:
        request = clause_review.review_request(history, parts)
    return dict(
        messages=[*request["messages"], dict(role="assistant", content=labels)],
        chat_template_kwargs=request["chat_template_kwargs"],
    )


def examples(data: bytes, target: Target) -> list[dict]:
    """Match each shuffled conversation with its authorization bit before relabeling."""
    curriculum = action_study.Curriculum.GRADES if target == Target.GRADES else action_study.Curriculum.BROAD
    work = action_study.exercises(curriculum)
    random.Random(action_study.SEED).shuffle(work)
    return [
        decision(item, json.loads(line)["messages"], target) for item, line in zip(work, data.splitlines(), strict=True)
    ]


@click.command()
@click.argument("source", type=click.Path(path_type=Path, exists=True))
@click.argument("output", type=click.Path(path_type=Path))
@click.option("--target", type=click.Choice(Target, case_sensitive=False), default=Target.REVIEW)
def main(source: Path, output: Path, target: Target) -> None:
    if output.parent.stat().st_mode & 0o077:
        raise ValueError("Use a private directory")
    rows = examples(source.read_bytes(), target)
    counts = Counter(row["messages"][-1]["content"] for row in rows) if target in (Target.REVIEW, Target.INDEX) else None
    summary = interleave.audit(rows, interleave.LAST_ONLY)
    if summary["longest"] >= 1024:
        raise ValueError(f"Training context too short for {summary}")
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    with output.open("xb") as stream:
        output.chmod(0o600)
        stream.write(data)
    click.echo(dict(rows=len(rows), labels=counts, sha256=hashlib.sha256(data).hexdigest(), **summary))


if __name__ == "__main__":
    main()
