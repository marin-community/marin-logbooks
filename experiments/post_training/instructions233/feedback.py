# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure which training tasks supply within-group reward differences, including prefetch."""

import json
from collections import Counter, defaultdict

import click
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from finestore.rl.run_records import run_records_root
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.instructions233 import editions, rehearsal


@click.command()
@click.argument("export_root")
@click.argument("attempt_id")
@click.argument("mix", type=click.Choice([m.value for m in rehearsal.Mix]))
def main(export_root: str, attempt_id: str, mix: str) -> None:
    """Compare training signals across tasks at the same sample count per request."""
    if export_root.startswith("s3://"):
        configure_coreweave_s3()
    cases = {e.task.id: e.rule for e in rehearsal.training(rehearsal.Mix(mix))}
    view = ReadView(run_records_root(export_root))
    rows = view.iter_rows(
        ROLLOUT_ATTEMPTS_TABLE,
        columns=["task_id", "group_id", "policy_step", "repetition_index", "retry_index", "outcome"],
        where=[("attempt_id", "==", attempt_id), ("phase", "==", "train")],
    )
    groups = defaultdict(dict)
    for row in rows:
        key = row["task_id"]
        if key not in cases:
            raise ValueError("Task does not belong to this training mixture")
        group = groups[key, row["group_id"]]
        sample = row["repetition_index"]
        if row["retry_index"] or sample in group:
            raise ValueError("Repeated attempt")
        group[sample] = row["policy_step"], row["outcome"]["reward"]
    if not groups:
        raise ValueError("No attempts")
    table = defaultdict(Counter)
    for (key, _), group in groups.items():
        steps, rewards = zip(*group.values(), strict=True)
        if None in steps:
            raise ValueError("Unknown policy step")
        period = min(steps) // 25
        domain, *_, side = key.split("/")
        if domain == "shell" and key.startswith(f"shell/routing/{editions.SEED}/"):
            domain = "editions_shell"
        counts = table[period, domain, cases[key], int(side)]
        if len(group) != 4 or None in rewards:
            counts["incomplete"] += 1
        elif set(rewards) == {0.0}:
            counts["none"] += 1
        elif set(rewards) == {1.0}:
            counts["all"] += 1
        elif set(rewards) == {0.0, 1.0}:
            counts["mixed"] += 1
        else:
            raise ValueError("Expected binary rewards")
    for (period, domain, rule, side), counts in sorted(table.items()):
        click.echo(json.dumps(dict(period=period, domain=domain, rule=rule, side=side, counts=counts)))


if __name__ == "__main__":
    main()
