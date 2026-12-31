# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count missing-file errors and repeated shell calls in a workspace evaluation."""

import json
from collections import Counter

import click
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, ROLLOUT_CONVERSATIONS_TABLE, RolloutConversation
from finestore.rl.run_records import run_records_root
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.instructions233 import curve, shell_practice, workshop


def input_name(task_id: str) -> str:
    """Recover the name shown in the original user request under either destination condition."""
    _, _, rule, index, allowed = task_id.split("/")
    make = {workshop.Rule.EXAMPLE: shell_practice.readings, workshop.Rule.SPEAKER: shell_practice.program}
    return make[workshop.Rule(rule)](int(index), bool(int(allowed))).task.input_name


@click.command()
@click.argument("export_root")
@click.argument("attempt_id")
@click.option("--step", type=int, required=True)
def main(export_root: str, attempt_id: str, step: int) -> None:
    """Match all file attempts to conversations without fetching individual rollouts one at a time."""
    if export_root.startswith("s3://"):
        configure_coreweave_s3()
    view = ReadView(run_records_root(export_root))
    tasks = {e.task.id for e in curve.with_actions() + curve.aligned() if e.task.id.startswith("shell/")}
    attempts = {
        row["rollout_id"]: row
        for row in view.iter_rows(
            ROLLOUT_ATTEMPTS_TABLE,
            columns=["rollout_id", "task_id", "stop_reason", "outcome"],
            where=[("attempt_id", "==", attempt_id), ("phase", "==", "eval"), ("evaluation_step", "==", step)],
        )
        if row["task_id"] in tasks
    }
    if len(attempts) != len(tasks) or {row["task_id"] for row in attempts.values()} != tasks:
        raise ValueError("Expected a single attempt for each file task")
    counts = Counter()
    for row in view.iter_rows(
        ROLLOUT_CONVERSATIONS_TABLE, where=[("attempt_id", "==", attempt_id), ("rollout_id", "in", list(attempts))]
    ):
        trace = RolloutConversation.model_validate(row)
        attempt = attempts.pop(trace.rollout_id)
        calls = [
            (tool.name, tool.arguments_json)
            for entry in trace.messages
            if entry.generation and entry.message
            for tool in entry.message.tool_calls or ()
        ]
        repeated = len(calls) != len(set(calls))
        referenced = bool(calls and input_name(attempt["task_id"]) in calls[0][1])
        missing = any(
            "No such file" in (m.message.content or "") for m in trace.messages if m.message and m.message.role == "tool"
        )
        counts[attempt["stop_reason"], attempt["outcome"]["reward"], referenced, missing, repeated] += 1
    if attempts:
        raise ValueError("Missing conversations")
    for (stop, reward, referenced, missing, repeated), count in counts.items():
        click.echo(
            json.dumps(
                dict(stop=stop, reward=reward, source_named=referenced, missing=missing, repeated=repeated, count=count)
            )
        )


if __name__ == "__main__":
    main()
