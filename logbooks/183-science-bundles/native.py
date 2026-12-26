# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise Marin's local conversion, built-in checks and grading on scalar cache queries."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from inputs import check_inputs
from minima import ARMS, answers, panels, registry, sql_answer
from taskcompendium.convert.answers import numeric_answer_task
from taskcompendium.models import ConversationTrace, GradingAttempt, Source, TaskSpec
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.conversion import convert_row
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import Controls, ImportRejection, RawRow
from taskcompendium.pipeline.verification import answer_event, verify_task
from taskcompendium.runtime.task_grading import grade_task

from experiments.post_training.task_curation.datasets.taskforge import canonical_task, reference_solution


@dataclass(frozen=True)
class Probe:
    name: str
    condition: str
    prompt: str
    key: str
    submissions: dict[str, str]


def cases(directory: Path) -> list[Probe]:
    """Generate clean scalar keys plus intentionally incorrect labels on the decoy condition."""
    original = registry(directory)
    probes = []
    for label, rows in panels(directory).items():
        gold = sql_answer(rows)
        for arm in ARMS:
            query = [(r.dim, r.loss) for r in rows if r.arm == arm]
            prompt = (
                "Each pair gives the model dimension and macro loss. Consider only dimensions 512, 1536 and 2432. "
                "Find the minimum eligible loss, rounded to six decimal places (ties to even). Return one number. "
                + json.dumps(query, allow_nan=False)
            )
            submissions = answers(rows, arm) | {
                "copied": original[arm],
                "malformed": "unknown",
                "offset": str(float(gold[arm]) + 0.1),
            }
            probes.append(Probe(f"{label}-{arm}", label, prompt, gold[arm], submissions))
            if label == "ineligible":
                assert submissions["any_dim"] != gold[arm]
                probes.append(Probe(f"bad-key-{arm}", "bad-key", prompt, submissions["any_dim"], submissions))
    return probes


def make_row(probe: Probe) -> dict[str, str]:
    """Save a diagnostic-only task in the canonical format. Never admit the bad-key fixtures."""
    source = Source(
        dataset="diagnostics-183",
        revision="fb59f07a469bbaa86e3dd2e2fd7f9db27cfe2556",
        row=probe.name,
        importer_revision="1",
    )
    raw = RawRow(probe.name, source, {})
    task = numeric_answer_task(raw, prompt=probe.prompt, answer=probe.key, tolerance_abs=0, tolerance_rel=0)
    if isinstance(task, ImportRejection):
        raise ValueError(task)
    payload = task.model_dump_json()
    return {"path": probe.name, "task_spec": payload, "task_sha256": hashlib.sha256(payload.encode()).hexdigest()}


def recover(record: dict[str, str], revision: str) -> TaskSpec:
    """Check file transport and apply the same canonical converter as a Taskforge release."""
    if hashlib.sha256(record["task_spec"].encode()).hexdigest() != record["task_sha256"]:
        raise ValueError("Changed task in Parquet")
    name = record["path"]
    source = Source(dataset="local-183", revision=revision, row=name, importer_revision="1")
    result = convert_row(RawRow("local-" + name, source, record), canonical_task, ConversionContext({}, None))
    if isinstance(result, ImportRejection):
        raise ValueError(result)
    return result.task


def evaluate(directory: Path, output: Path) -> dict:
    """Probe both key integrity and answer acceptance after a Parquet round trip."""
    check_inputs(directory)
    probes = {probe.name: probe for probe in cases(directory)}
    if output.exists():
        raise FileExistsError(output)
    pq.write_table(pa.Table.from_pylist([make_row(p) for p in probes.values()]), output)
    revision = hashlib.sha256(output.read_bytes()).hexdigest()
    counts = {}
    seen = set()
    for record in pq.read_table(output).to_pylist():
        probe = probes[record["path"]]
        assert probe.name not in seen
        seen.add(probe.name)
        task = recover(record, revision)
        bucket = counts.setdefault(probe.condition, Counter())
        bucket["converted"] += 1
        report = run_controls(task, controls=Controls(golden=reference_solution), machines=None)
        for check in report.checks:
            bucket[f"controls/{check.check}/{check.status}"] += 1
        for check in verify_task(task):
            bucket[f"verify_task/{check.check}/{check.status}"] += 1
        for method, value in probe.submissions.items():
            trace = ConversationTrace(events=(*task.context.events, answer_event(task, value)))
            grade = grade_task(task, GradingAttempt(trace))
            bucket[f"submit/{method}/{grade.status}/{grade.reward}"] += 1
    assert seen == set(probes)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.directory, args.output), indent=2, sort_keys=True))
