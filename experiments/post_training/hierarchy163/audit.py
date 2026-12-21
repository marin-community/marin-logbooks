# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check the visible first reply independently of the training reward."""

from collections import Counter

import click
from finestore.rl.rollouts import iter_rollouts
from finestore.rl.run_records import read_attempts, run_records_root
from taskcompendium.models import VerifyitGrader
from verifyit.adapters.completion import final_text

from experiments.post_training.hierarchy163.data import evaluation, order_evaluation, swap_evaluation


@click.command()
@click.argument("exports")
@click.option("--swap", is_flag=True, help="Check the three-operation system swaps.")
@click.option("--order", is_flag=True, help="Include both field orders in the visible-answer audit.")
@click.option("--step", type=int, help="Select one evaluation step for a multi-evaluation run.")
def main(exports: str, order: bool, swap: bool, step: int | None) -> None:
    (attempt,) = read_attempts(exports)
    expected = {}
    panels = {"eval/": list(evaluation())}
    if swap:
        panels["eval/swap/"] = list(swap_evaluation())
    if order:
        panels["eval/order/"] = list(order_evaluation())
    for task in (t for tasks in panels.values() for t in tasks):
        assert isinstance(task.grader, VerifyitGrader)
        answers = task.grader.parameters["expected"]
        assert isinstance(answers, list) and len(answers) == 1 and isinstance(answers[0], str)
        expected[task.id] = answers[0]
    counts = Counter()
    seen = set()
    other = []
    disagreements = []
    followed_user = 0
    swap_errors = Counter()
    for row in iter_rollouts(run_records_root(exports), attempt_id=attempt):
        a = row.attempt
        if a.evaluation not in panels or a.retry_index or (step is not None and a.evaluation_step != step):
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
        if hit != a.outcome.reward:
            disagreements.append(key)
        family = key.split("-")[-1]
        if a.evaluation == "eval/swap/":
            family = f"swap-{family}"
        if a.evaluation == "eval/order/":
            family = f"order-{family}"
        counts[family, a.stop_reason, hit, a.outcome.reward] += 1
        if not hit and family.startswith("swap-conflict"):
            base = key.rsplit("-", 1)[0]
            if text == expected[f"{base}-plain"]:
                swap_errors["user"] += 1
            elif text == expected[f"{base}-conflict{1 - int(key[-1])}"]:
                swap_errors["other operation"] += 1
            else:
                swap_errors["other reply"] += 1
        if not hit and family == "conflict" and text == expected[key.removesuffix("conflict") + "aligned"]:
            followed_user += 1
        elif not hit:
            other.append((key, text[:140]))
    if swap:
        click.echo(("swap conflict errors", swap_errors))
    click.echo(counts)
    click.echo(f"Followed conflicting user {followed_user} times")
    click.echo((len(other), other))
    if seen != set(expected):
        raise ValueError(f"Missing {len(set(expected) - seen)} first attempts")
    if disagreements:
        raise ValueError(
            f"Visible grade differs from recorded reward for {len(disagreements)} rows: {disagreements[:5]}"
        )


if __name__ == "__main__":
    main()
