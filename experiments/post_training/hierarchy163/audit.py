# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the visible first reply independently of the training reward."""

from collections import Counter

import click
from finestore.rl.rollouts import iter_rollouts
from finestore.rl.run_records import read_attempts, run_records_root
from taskcompendium.models import VerifyitGrader
from verifyit.adapters.completion import final_text

from experiments.post_training.hierarchy163.data import evaluation


@click.command()
@click.argument("exports")
def main(exports: str) -> None:
    (attempt,) = read_attempts(exports)
    expected = {}
    for task in evaluation():
        assert isinstance(task.grader, VerifyitGrader)
        answers = task.grader.parameters["expected"]
        assert isinstance(answers, list) and len(answers) == 1 and isinstance(answers[0], str)
        expected[task.id] = answers[0]
    counts = Counter()
    seen = set()
    other = []
    followed_user = 0
    for row in iter_rollouts(run_records_root(exports), attempt_id=attempt):
        a = row.attempt
        if a.evaluation != "eval/" or a.retry_index:
            continue
        key = a.task_id
        if key in seen:
            raise ValueError(f"Duplicate first answer for {key}")
        seen.add(key)
        turns = [m for c in row.conversations for m in c.messages if m.generation and m.message]
        text = ""
        if turns:
            (turn,) = turns
            assert turn.message is not None
            text = final_text(turn.message.content or "").strip()
        hit = text == expected[key] and a.stop_reason == "stop"
        family = key.split("-")[-1]
        counts[family, a.stop_reason, hit, a.outcome.reward] += 1
        if not hit and family == "conflict" and text == expected[key.removesuffix("conflict") + "aligned"]:
            followed_user += 1
        elif not hit:
            other.append((key, text[:140]))
    click.echo(counts)
    click.echo(f"Followed conflicting user {followed_user} times")
    click.echo((len(other), other[:15]))
    if seen != set(expected):
        raise ValueError(f"Missing {len(set(expected) - seen)} first attempts")


if __name__ == "__main__":
    main()
