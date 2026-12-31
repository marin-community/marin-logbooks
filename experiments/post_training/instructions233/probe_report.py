# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit a finished RL run and compare its initial and final learning probes."""

import json
import math
from collections import Counter
from enum import StrEnum

import click
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from finestore.rl.run_records import (
    EvaluationTaskRow,
    LaunchState,
    read_attempt,
    read_attempt_metrics,
    read_evaluations,
    run_records_root,
)
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.instructions233 import curve, paired, rehearsal, reminder, workshop


def panel(rows: list[EvaluationTaskRow], step: int, cases: list[workshop.Example]) -> reminder.Panel:
    """Keep failures and require both branches of each expected probe exactly once."""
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
        source, *_, index, side = row.task_id.split("/")
        decisions.setdefault((source, case.rule, int(index)), {})[int(side)] = answer.passed
    if expected:
        raise ValueError("Incomplete practice evaluation")
    return reminder.Panel({key: pair[0] and pair[1] for key, pair in decisions.items()}, 0, tokens)


def missing_rewards(export_root: str, attempt_id: str) -> Counter[str]:
    """Count ungraded training attempts by cause, including prefetched work."""
    rows = ReadView(run_records_root(export_root)).iter_rows(
        ROLLOUT_ATTEMPTS_TABLE,
        columns=["failure", "outcome"],
        where=[("attempt_id", "==", attempt_id), ("phase", "==", "train")],
    )
    causes: Counter[str] = Counter()
    for row in rows:
        outcome = row["outcome"]
        if outcome["reward"] is None:
            failure = row["failure"] or {}
            causes[failure.get("cause_type") or failure.get("exception_type") or outcome["status"]] += 1
    return causes


@click.command()
@click.argument("export_root")
@click.argument("attempt_id")
@click.option("--updates", type=click.IntRange(1), required=True)
@click.option("--curve-period", type=click.IntRange(1))
@click.option("--with-actions", is_flag=True, help="Require every workspace probe in addition to the text probes.")
@click.option("--paths", is_flag=True, help="Also verify the matched filename control.")
@click.option("--exported-curve", is_flag=True, help="Require the final policy in addition to the learning curve.")
def main(
    export_root: str,
    attempt_id: str,
    updates: int,
    curve_period: int | None,
    with_actions: bool,
    paths: bool,
    exported_curve: bool,
) -> None:
    """Check the attempt receipt and all updates before reporting practice changes."""
    if paths and not with_actions:
        raise click.UsageError("Use --paths with --with-actions")
    if with_actions and not curve_period:
        raise click.UsageError("Workspace probes require --curve-period")
    if export_root.startswith("s3://"):
        configure_coreweave_s3()
    record = read_attempt(export_root, attempt_id)
    if record is None or record.result is None or record.result.state != LaunchState.SUCCEEDED:
        raise ValueError("Missing successful native receipt")
    model = record.result.model
    if exported_curve and not curve_period:
        raise click.UsageError("Use --exported-curve with --curve-period")
    if curve_period and updates % curve_period:
        raise ValueError("Expected complete evaluation periods")
    if curve_period and not exported_curve:
        if model is not None:
            raise ValueError("Expected a checkpoint-free curve")
    elif model is None or model.global_step != updates:
        raise ValueError("Missing final policy")
    metrics = read_attempt_metrics(export_root, attempt_id)
    incomplete = {}
    for i in range(1, updates + 1):
        step = metrics[i]
        if step["trainer/global_step"] != i:
            raise ValueError(f"Mismatched update at step {i}")
        coverage = step["reward/verifier_score_coverage"]
        if coverage != 1:
            incomplete[i] = coverage
        if not all(math.isfinite(step[k]) for k in ("policy/raw_grad_norm", "policy/policy_loss")):
            raise ValueError(f"Nonfinite training metric at step {i}")
    if incomplete:
        causes = missing_rewards(export_root, attempt_id)
        raise ValueError(
            f"Incomplete verifier coverage by step {incomplete}. "
            f"Ungraded training attempts including prefetch {dict(causes)}"
        )
    rows = read_evaluations(export_root, attempt_id=attempt_id)
    if curve_period:
        cases = curve.with_actions() if with_actions else curve.probes()
    else:
        cases = rehearsal.practice(rehearsal.PROBE_SEED, rehearsal.PROBE_PAIRS)
    if paths:
        aligned = [r for r in rows if r.task_id.startswith("shell/aligned/")]
        rows = [r for r in rows if not r.task_id.startswith("shell/aligned/")]
        controls = curve.aligned()
        for i in range(0, updates + 1, curve_period or updates):
            control = panel(aligned, i, controls)
            click.echo(json.dumps(dict(step=i, aligned=sum(control.joint.values()), tokens=control.generated)))
    before = panel(rows, 0, cases)
    for i in range(0, updates + 1, curve_period or updates):
        current = panel(rows, i, cases)
        solved = Counter(source for (source, _, _), passed in current.joint.items() if passed)
        totals = Counter(source for source, _, _ in current.joint)
        click.echo(json.dumps(dict(step=i, joint=solved, pairs=totals, tokens=current.generated)))
        if i:
            change = paired.comparison(before, current)
            # The native score table supplies completion counts only.
            del change["total_token_ratio"]
            click.echo(json.dumps(change))


if __name__ == "__main__":
    main()
