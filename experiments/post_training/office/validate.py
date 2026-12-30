# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify private teacher output, replay every TaskSpec on CPU and freeze a local release."""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from hashlib import sha256
from itertools import batched
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pyarrow as pa
import pyarrow.parquet as pq
from rolloutengine.harness.office.registry import OPERATIONS
from rolloutengine.harness.office.runtime import INTERFACE, OfficeProvider
from rolloutengine.models import TraceMode
from taskcompendium.grading_result import Outcome
from taskcompendium.models import TaskSpec

from experiments.post_training.festival.corpus import Split, engine, rollout, state_task

from .language import MODEL, REVISION, brief, verdict
from .plans import UNSEEN, VERSION, MissingPrerequisite, Plan, outcome, plans
from .policy import Control, Policy


def task_for(plan: Plan, message: str) -> TaskSpec:
    initial, key = plan.fixture()
    goal = outcome(plan, initial, key)
    for i, step in enumerate(plan.steps):
        reduced = replace(plan, steps=plan.steps[:i] + plan.steps[i + 1 :])
        try:
            alternative = outcome(reduced, initial, key)
        except MissingPrerequisite:
            continue
        if alternative.canonical() == goal.canonical():
            raise ValueError(f"Unnecessary operation {step} for {plan.key}")
    labels = {"split": plan.split.value, "family": plan.family, "suite": plan.suite, "apps": ",".join(sorted(plan.apps))}
    return state_task(
        plan.key,
        message,
        INTERFACE,
        OfficeProvider(),
        initial.model_dump(),
        goal.canonical(),
        labels,
        dataset="office",
        version=VERSION,
    )


def exercise(batch: tuple[tuple[Plan, str], ...]) -> list[str]:
    async def run():
        runtime = engine()
        result = []
        for plan, message in batch:
            raw = task_for(plan, message).model_dump_json()
            task = TaskSpec.model_validate_json(raw)
            spec = rollout(task, TraceMode.MESSAGES)
            if plan.split in {Split.TRAIN, Split.FAMILY}:
                for tool in task.interaction_tools:
                    if tool.name in OPERATIONS and OPERATIONS[tool.name][0] in UNSEEN:
                        raise ValueError("Holdout visible")
            for control in Control:
                response = await runtime.run_task(spec, Policy(plan, control))
                if response.grade.status != Outcome.GRADED or response.grade.reward != float(
                    control == Control.REFERENCE
                ):
                    raise ValueError((task.id, control, response.grade))
            result.append(raw)
        return result

    return asyncio.run(run())


def accepted(sources: list[Path]) -> list[tuple[Plan, dict]]:
    population = {p.key: p for p in plans()}
    rows = {}
    texts = set()
    for source in sources:
        for path in ([source] if source.is_file() else sorted(source.glob("part-*.jsonl"))):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                p = population[row["key"]]
                if row["key"] in rows:
                    continue
                if (row["model"], row["revision"]) != (MODEL, REVISION):
                    raise ValueError("Unexpected teacher")
                if row["facts"] != sha256(brief(p, row["attempt"]).encode()).hexdigest():
                    raise ValueError(f"Inputs changed for {p.key}")
                if row["verdict"] != "pass" or verdict(p, row) != "pass":
                    continue
                message = row["message"]
                if message in texts:
                    raise ValueError("Non-unique prompt")
                texts.add(message)
                rows[p.key] = (p, row)
    return list(rows.values())


def effects(plan: Plan) -> tuple:
    """Compare changed application fields and symbolic values without names, IDs, action order or prose."""
    changes = []
    for name in plan.steps:
        app, op = OPERATIONS[name]
        changes.extend((app, key, repr(value)) for key, value in op.changes.items())
    return tuple(sorted(changes))


def validate(rows: list[tuple[Plan, dict]], dest: Path, workers: int):
    if not rows:
        raise ValueError("Empty release")
    directory = dest / VERSION
    directory.mkdir(parents=True, exist_ok=False)
    splits = defaultdict(list)
    batches = list(batched(((p, row["message"]) for p, row in rows), 24))
    with ProcessPoolExecutor(workers) as pool:
        for i, (batch, verified) in enumerate(zip(batches, pool.map(exercise, batches), strict=True)):
            for (plan, _), raw in zip(batch, verified, strict=True):
                splits[plan.split].append(raw)
            if i % 20 == 0:
                print(f"Checked {sum(map(len,splits.values()))} / {len(rows)}", flush=True)
    for split, items in splits.items():
        table = pa.table({"task_spec": items})
        output = directory / f"{split}.parquet"
        pq.write_table(table, output, compression="zstd")
        if not pq.read_table(output).equals(table):
            raise ValueError("Parquet round-trip failed")
    (directory / "teacher.jsonl").write_text("".join(json.dumps(row) + "\n" for _, row in rows))
    summary = dict(
        version=VERSION,
        teacher=MODEL,
        revision=REVISION,
        counts={k: len(v) for k, v in splits.items()},
        workflows=len(rows),
        omissions=sum(len(p.steps) for p, _ in rows),
        signatures=len({tuple(sorted(p.steps)) for p, _ in rows}),
        distinct_effects=len({effects(p) for p, _ in rows}),
        cross_application=sum(len(p.apps) > 1 for p, _ in rows),
        dependent=sum(p.ordered for p, _ in rows),
        families=Counter(p.family for p, _ in rows),
        apps=Counter(app for p, _ in rows for app in p.apps),
        lengths=Counter(len(p.steps) for p, _ in rows),
        controls=list(Control),
        rollouts=len(rows) * len(Control),
        linked=sum(any(OPERATIONS[s][1].inputs or OPERATIONS[s][1].requires for s in p.steps) for p, _ in rows),
        files={path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(directory.iterdir())},
    )
    if summary["signatures"] != len(rows) or summary["distinct_effects"] != len(rows):
        raise ValueError("Duplicate signature")
    freeze(dest, summary)


def freeze(dest: Path, summary: dict):
    """Pin ordering and ZIP member timestamps so independent replays yield identical bytes."""
    directory = dest / VERSION
    summary["apps"] = dict(sorted(summary["apps"].items()))
    (directory / "validated.json").write_text(json.dumps(summary, indent=2) + "\n")
    path = dest / f"{VERSION}.zip"
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as release:
        for item in sorted(directory.iterdir()):
            release.writestr(ZipInfo(item.name), item.read_bytes(), compress_type=ZIP_DEFLATED)
    print(summary, sha256(path.read_bytes()).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    validate(accepted(args.sources), args.dest, args.workers)


if __name__ == "__main__":
    main()
