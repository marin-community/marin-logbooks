# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check actual saved files and normal completion independently of the training reward."""

import json
from collections import Counter
from dataclasses import dataclass

import click
from finestore.layout import BlobTables, parse_uri
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from finestore.rl.run_records import read_evaluations, run_records_root
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.instructions233 import curve, workspace


@dataclass(frozen=True)
class FileResult:
    rewarded: bool
    exact: bool
    stopped: bool


def report(results: dict[str, FileResult]) -> dict[str, int]:
    """Count complete pairs separately for file contents and normal episode termination."""
    before = {k.removesuffix("/0"): v for k, v in results.items() if k.endswith("/0")}
    after = {k.removesuffix("/1"): v for k, v in results.items() if k.endswith("/1")}
    if before.keys() != after.keys() or len(results) != len(before) * 2:
        raise ValueError("Expected matched file revisions")
    pairs = [(v, after[k]) for k, v in before.items()]
    return dict(
        pairs=len(pairs),
        exact_pairs=sum(a.exact and b.exact for a, b in pairs),
        finished_pairs=sum(a.exact and b.exact and a.stopped and b.stopped for a, b in pairs),
        rewarded_without_exact_file=sum(v.rewarded and not v.exact for v in results.values()),
        exact_unrewarded=sum(v.exact and not v.rewarded for v in results.values()),
        exact_files=sum(v.exact for v in results.values()),
        exact_and_finished=sum(v.exact and v.stopped for v in results.values()),
    )


@click.command()
@click.argument("export_root")
@click.argument("attempt_id")
def main(export_root: str, attempt_id: str) -> None:
    """Read only captured workspace files for the validation panel in a given attempt."""
    if export_root.startswith("s3://"):
        configure_coreweave_s3()
    tasks = {r.task.id: r.expected.encode() for r in curve.with_actions() if r.task.id.startswith("shell/")}
    rows = read_evaluations(export_root, attempt_id=attempt_id)
    view = ReadView(run_records_root(export_root))
    attempts = {
        r["rollout_id"]: r
        for r in view.iter_rows(
            ROLLOUT_ATTEMPTS_TABLE,
            columns=["rollout_id", "task_id", "evaluation_step", "stop_reason", "artifacts"],
            where=[("attempt_id", "==", attempt_id), ("phase", "==", "eval")],
        )
        if r["task_id"] in tasks
    }
    if not rows:
        raise ValueError("No evaluation records")
    for step in sorted({r.step for r in rows}):
        results = {}
        stops: Counter[str] = Counter()
        selected = [r for r in rows if r.task_id in tasks and r.step == step]
        blobs = {}
        for item in selected:
            (answer,) = item.answers
            if answer.rollout_id is None:
                raise ValueError("Missing rollout identity")
            attempt = attempts.pop(answer.rollout_id)
            key = item.task_id
            if attempt["task_id"] != key or attempt["evaluation_step"] != step or key in results:
                raise ValueError("Mismatched workspace records")
            stops[attempt["stop_reason"]] += 1
            if attempt["artifacts"]:
                (file,) = attempt["artifacts"]
                if file["path"] != workspace.filename(key.removeprefix("shell/")):
                    raise ValueError("Unexpected output path")
                ref = parse_uri(file["uri"])
                if ref is None or ref.table != BlobTables.DESCRIPTORS or ref.key in blobs.values():
                    raise ValueError("Invalid or repeated file reference")
                blobs[key] = ref.key
            results[key] = FileResult(answer.passed, False, attempt["stop_reason"] == "stop")
        contents = view.read_blobs(list(blobs.values()))
        for key, name in blobs.items():
            actual = contents[name]
            exact = actual in (tasks[key], tasks[key] + b"\n")
            result = results[key]
            results[key] = FileResult(result.rewarded, exact, result.stopped)
        if results.keys() != tasks.keys():
            raise ValueError("Incomplete workspace evaluation")
        click.echo(json.dumps(dict(step=step, stops=stops, **report(results))))


if __name__ == "__main__":
    main()
