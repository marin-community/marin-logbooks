# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pair exact text revisions with the same requested contents delivered through a workspace."""

import json
from collections import Counter
from dataclasses import replace

import click
from finestore.rl.run_records import read_evaluations
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.instructions233 import curve, paired, probe_report, reminder, saved


def overlap(text: reminder.Panel, files: reminder.Panel) -> dict:
    """Count pairs solved in both presentations and pairs lost in each direction."""
    reference = replace(text, joint={("shell", rule, i): won for (_, rule, i), won in text.joint.items()})
    delta = paired.comparison(reference, files)
    counts: Counter[str] = Counter()
    for key, passed in reference.joint.items():
        _, rule, _ = key
        counts[f"{rule}/{int(passed)}{int(files.joint[key])}"] += 1
    return dict(
        counts=counts,
        text_tokens=text.generated,
        file_tokens=files.generated,
        delta_interval=delta["delta_interval"],
    )


@click.command()
@click.argument("export_root")
@click.argument("attempt_id")
def main(export_root: str, attempt_id: str) -> None:
    """Compare both filename conditions with direct delivery at every measurement."""
    if export_root.startswith("s3://"):
        configure_coreweave_s3()
    examples = [e for e in curve.probes() if e.task.id.startswith("delivery/")]
    prompts = {e.task.id: e.expected for e in examples}
    rows = [r for r in read_evaluations(export_root, attempt_id=attempt_id) if r.task_id in prompts]
    for prefix, tasks in (("shell/delivery/", curve.with_actions()), ("shell/aligned/", curve.aligned())):
        expected = {e.task.id.replace(prefix, "delivery/"): e.expected for e in tasks if e.task.id.startswith(prefix)}
        if expected != prompts:
            raise ValueError("Different targets")
        for step, files in saved.panels(export_root, attempt_id, tasks).items():
            text = probe_report.panel(rows, step, examples)
            click.echo(json.dumps(dict(step=step, setting=prefix, **overlap(text, files))))


if __name__ == "__main__":
    main()
