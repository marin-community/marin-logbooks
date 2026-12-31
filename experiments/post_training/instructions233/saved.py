# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check actual saved files and normal completion independently of the training reward."""

import json
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum

import click
from finestore.layout import BlobTables, parse_uri
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from finestore.rl.run_records import read_evaluations, run_records_root
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.instructions233 import curve, paired, reminder, workshop, workspace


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


def finished(results: dict[str, FileResult], tokens: int) -> reminder.Panel:
    """Require both matched files and normal termination on each branch."""
    joint: dict[tuple[str, StrEnum, int], bool] = {}
    for key, result in results.items():
        if key.endswith("/0"):
            other = results[key[:-1] + "1"]
            _, _, label, index, _ = key.split("/")
            joint["shell", workshop.Rule(label), int(index)] = (
                result.exact and result.stopped and other.exact and other.stopped
            )
    if len(joint) * 2 != len(results):
        raise ValueError("Incomplete or duplicate workspace pairs")
    return reminder.Panel(joint, 0, tokens)


def panels(export_root: str, attempt_id: str, examples: list[workshop.Example]) -> dict[int, reminder.Panel]:
    """Compare captured workspace files to both targets and to the starting file."""
    if export_root.startswith("s3://"):
        configure_coreweave_s3()
    cases = {r.task.id: r for r in examples if r.task.id.startswith("shell/")}
    tasks = {key: case.expected.encode() for key, case in cases.items()}
    scores = {}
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
        labels: Counter[str] = Counter()
        tokens = 0
        blobs = {}
        for item in selected:
            (answer,) = item.answers
            if answer.response_token_count is None:
                raise ValueError("Missing workspace token usage")
            tokens += answer.response_token_count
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
            other = tasks[key[:-1] + str(1 - int(key[-1]))]
            initial = cases[key].task.messages[2]["content"].encode().removesuffix(b"\n")
            content = actual.removesuffix(b"\n")
            if exact:
                label = "exact"
            elif content == other:
                label = "opposite"
            elif content == initial:
                label = "unchanged"
            else:
                label = "other"
            labels[f"{key.split('/')[2]}/{key[-1]}/{label}"] += 1
            result = results[key]
            results[key] = FileResult(result.rewarded, exact, result.stopped)
        if results.keys() != tasks.keys():
            raise ValueError("Incomplete workspace evaluation")
        scores[step] = finished(results, tokens)
        click.echo(
            json.dumps(dict(step=step, stops=stops, files=labels, missing=len(tasks) - len(blobs), **report(results)))
        )
    return scores


def contrast(name: str, before: dict[int, reminder.Panel], after: dict[int, reminder.Panel]) -> None:
    """Report paired effects for the same content tasks at each evaluated step."""
    if before.keys() != after.keys():
        raise ValueError("Different evaluation steps")
    for step, reference in before.items():
        delta = paired.comparison(reference, after[step])
        del delta["total_token_ratio"]
        click.echo(json.dumps(dict(step=step, comparison=name, **delta)))


@click.command()
@click.argument("export_root")
@click.argument("attempt_id")
@click.option("--compare", type=(str, str), help="Second export root and attempt. Resample within workflow.")
@click.option("--paths", is_flag=True, help="Include matching destinations and compare within each run.")
def main(export_root: str, attempt_id: str, compare: tuple[str, str] | None, paths: bool) -> None:
    """Check one workspace evaluation series or compare two matched series."""
    cases = curve.with_actions()
    before = panels(export_root, attempt_id, cases)
    if compare:
        after = panels(*compare, cases)
        contrast("between runs, conflicting", before, after)
    if paths:
        controls = curve.aligned()
        matched = panels(export_root, attempt_id, controls)
        contrast("matching vs conflicting, first run", before, matched)
        if compare:
            second = panels(*compare, controls)
            contrast("matching vs conflicting, second run", after, second)
            contrast("between runs, matching", matched, second)


if __name__ == "__main__":
    main()
