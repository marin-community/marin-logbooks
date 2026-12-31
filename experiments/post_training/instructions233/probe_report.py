# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit a finished RL run and compare its initial and final learning probes."""

import json
import math
from collections import Counter
from enum import StrEnum

import click
from finestore.rl.run_records import (
    EvaluationTaskRow,
    LaunchState,
    read_attempt,
    read_attempt_metrics,
    read_evaluations,
)
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.instructions233 import paired, rehearsal, reminder


def panel(rows: list[EvaluationTaskRow], step: int) -> reminder.Panel:
    """Keep failures and require both branches of each expected probe exactly once."""
    cases = rehearsal.practice(rehearsal.PROBE_SEED, rehearsal.PROBE_PAIRS)
    expected = {c.task.id: c for c in cases}
    decisions: dict[tuple[str, StrEnum, int], dict[int, bool]] = {}
    tokens = 0
    for row in rows:
        if row.step != step:
            continue
        if row.task_id not in expected:
            raise ValueError("Unexpected or duplicate practice task")
        case = expected.pop(row.task_id)
        (answer,) = row.answers
        if answer.response_token_count is None:
            raise ValueError("Missing token usage")
        tokens += answer.response_token_count
        source, _, index, side = row.task_id.split("/")
        decisions.setdefault((source, case.rule, int(index)), {})[int(side)] = answer.passed
    if expected:
        raise ValueError("Incomplete practice evaluation")
    return reminder.Panel({key: pair[0] and pair[1] for key, pair in decisions.items()}, 0, tokens)


@click.command()
@click.argument("export_root")
@click.argument("attempt_id")
@click.option("--updates", type=click.IntRange(1), required=True)
def main(export_root: str, attempt_id: str, updates: int) -> None:
    """Check the attempt receipt and all updates before reporting practice changes."""
    if export_root.startswith("s3://"):
        configure_coreweave_s3()
    record = read_attempt(export_root, attempt_id)
    if record is None or record.result is None or record.result.state != LaunchState.SUCCEEDED:
        raise ValueError("Missing successful native receipt")
    model = record.result.model
    if model is None or model.global_step != updates:
        raise ValueError("Missing final policy")
    metrics = read_attempt_metrics(export_root, attempt_id)
    for i in range(1, updates + 1):
        step = metrics[i]
        if step["trainer/global_step"] != i or step["reward/verifier_score_coverage"] != 1:
            raise ValueError(f"Incomplete reward accounting at step {i}")
        if not all(math.isfinite(step[k]) for k in ("policy/raw_grad_norm", "policy/policy_loss")):
            raise ValueError(f"Nonfinite training metric at step {i}")
    rows = read_evaluations(export_root, attempt_id=attempt_id)
    before, after = panel(rows, 0), panel(rows, updates)
    change = paired.comparison(before, after)
    # The native score table supplies completion counts only.
    del change["total_token_ratio"]
    for i, p in [(0, before), (updates, after)]:
        solved = Counter(source for (source, _, _), passed in p.joint.items() if passed)
        click.echo(json.dumps(dict(step=i, joint=solved, tokens=p.generated)))
    click.echo(json.dumps(change))


if __name__ == "__main__":
    main()
