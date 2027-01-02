# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Assemble the admitted Snowball v0.25 follow-up mixture inside East 08A."""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from finestore.rl.strata import SelectionDefinition, TaskStrata
from pydantic import ValidationError
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.validation import task_machine_reason
from shellbox.machine import Backend, NetworkPolicy
from taskcompendium.identity import stored_task_digest
from taskcompendium.models import (
    GraderMachine,
    NoGrader,
    ScriptGrader,
    TaskSpec,
    VerifyitGrader,
    judge_spec,
    verifyit_spec,
)
from taskcompendium.pipeline.fingerprints import deduplication_key
from taskcompendium.pipeline.sampling import seeded_order, seeded_sample
from verifyit.spec import IfevalSpec
from zephyr.writers import write_parquet_file

from experiments.post_training.task_curation.datasets.swe_rebench_v2.sealed import sealed_task
from experiments.post_training.task_curation.selection import (
    FULL_VALIDATION_FILENAME,
    TASK_MANIFEST_FILENAME,
    TASK_MANIFEST_SCHEMA,
    TASK_SCHEMA,
    TASK_SPEC_COLUMN,
    TRAIN_FILENAME,
    VALIDATION_FILENAME,
    _active_selection_row,
    _grader_kind,
    _panel_keys,
    _parquet_rows,
    _publish_selection,
)

REGION = "s3://marin-us-east-08a/"
TASKFORGE_DIGEST = "4e38aaec9f149f42b6f3d4b434f39dcab6988bb1417c8b060565f91c729769c9"
TASKFORGE_PHASE_COUNTS = (100, 550)
REALIF_COUNTS = (71, 82)
SWE_TRAINING_ROWS = 216
ORDINALITY_DIGEST = "1296c4c28d77118b9d3a362d3997e1343ba0a31ce994a8f847f51d0123e3fda3"
SWE_DIGEST = "e8046526947e919c93b914e092023b1f583045ce220807722bfe3d20cc61a77b"
SEED = 20270101
VALIDATION_QUOTAS = {"realif": 33, "cascade-if": 33, "ordinality": 67, "taskforge-swe": 67}
CASCADE_TRAINING_ROWS = 3_000
TRAINING_UPDATES = 50
PROMPT_GROUPS = 48
BATCH_SHARES = {
    "realif-coding": Fraction(1, 12),
    "realif-other": Fraction(1, 12),
    "cascade-if": Fraction(1, 6),
    "ordinality": Fraction(1, 3),
    "taskforge-swe": Fraction(1, 3),
}
ORDINALITY_TYPES = frozenset(("count", "kth", "kth_from_last", "relative", "ordered_list"))
REALIF_DOMAINS = frozenset(("coding", "data", "ops", "research", "writing"))
PUBLIC_JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
PUBLIC_JUDGE_ENDPOINT = "https://api.together.ai/v1"


@dataclass(frozen=True)
class Row:
    task: TaskSpec
    raw: str
    part: str
    family: str
    source: str
    constraint_families: tuple[str, ...] = ()

    @property
    def batch_family(self) -> str:
        if self.part == "realif":
            return "realif-coding" if self.family == "coding" else "realif-other"
        return self.part

    def record(self) -> dict:
        strata = TaskStrata(
            family=self.batch_family,
            source=self.source,
            topic=self.family,
            agentic="agentic" in self.task.tags,
        )
        return {TASK_SPEC_COLUMN: self.raw, **strata.model_dump()}


def task_from_json(raw: str, source: str) -> TaskSpec:
    try:
        return TaskSpec.model_validate_json(raw)
    except ValidationError as exc:
        kinds = sorted({error["type"] for error in exc.errors(include_input=False, include_context=False)})
        raise ValueError(f"Invalid TaskSpec in {source}: {kinds}") from None


def pinned_json(path: str) -> bytes:
    expected = Path(path).stem.rsplit("sha256-", 1)[-1]
    data = StoragePath(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Accepted JSON source failed its pinned checksum")
    return data


def verify_parquet(path: str, digest: str) -> None:
    with StoragePath(path).open() as source:
        observed = hashlib.file_digest(source, "sha256").hexdigest()
    if observed != digest:
        raise ValueError("Parquet source failed its pinned checksum")


def taskforge(path: str, digest: str, *, agentic_count: int, chat_count: int) -> list[Row]:
    verify_parquet(path, digest)
    columns = ("task_spec", "task_sha256", "submission_sha256", "source_task_id", "family", "phase")
    rows = []
    phases = Counter()
    for item in _parquet_rows(StoragePath(path), *columns):
        raw = item["task_spec"]
        task = task_from_json(raw, "TaskForge")
        if not item["source_task_id"] or not all(len(item[key]) == 64 for key in ("task_sha256", "submission_sha256")):
            raise ValueError("TaskForge delivery is missing its accepted provenance")
        phases[item["phase"]] += 1
        if isinstance(task.grader, VerifyitGrader) and (judge := judge_spec(task.grader)) is not None:
            if judge.model not in ("", PUBLIC_JUDGE_MODEL):
                raise ValueError("TaskForge delivery judge differs from its pinned receipt")
            task = task.model_copy(
                update={
                    "grader": task.grader.model_copy(
                        update={"parameters": {**task.grader.parameters, "model": PUBLIC_JUDGE_MODEL}}
                    )
                }
            )
            raw = task.model_dump_json()
        rows.append(Row(task, raw, "taskforge-swe", item["family"], "taskforge-p1"))
    expected = {"agentic": agentic_count, "chat": chat_count}
    if phases != expected or len({row.task.id for row in rows}) != sum(expected.values()):
        raise ValueError("TaskForge delivery must match the pinned phase counts with unique delivery IDs")
    return rows


def bind_realif_machines(task: TaskSpec, *, private: bool) -> TaskSpec:
    """Bind accepted deterministic verifiers and pin private machines to regional Iris."""
    grader = task.grader
    if not isinstance(grader, ScriptGrader) or not isinstance(grader.placement, GraderMachine) or grader.judge:
        raise ValueError("Accepted RealIF rows must use an isolated deterministic verifier")
    verifier = grader.placement.environment
    if private:
        if verifier.network not in (None, NetworkPolicy.DENY):
            raise ValueError("Private RealIF verifier requires an unsupported network policy")
        verifier = verifier.model_copy(update={"required_backend": Backend.IRIS, "network": NetworkPolicy.DENY})
    grader = grader.model_copy(update={"placement": grader.placement.model_copy(update={"environment": verifier})})
    actor = task.environment_requirements
    if task_machine_reason(task) is not None:
        if private and actor.network not in (None, NetworkPolicy.DENY):
            raise ValueError("Private RealIF actor requires an unsupported network policy")
        actor = actor.model_copy(
            update={"required_backend": Backend.IRIS if private else Backend.DAYTONA, "network": NetworkPolicy.DENY}
        )
    return task.model_copy(update={"environment_requirements": actor, "grader": grader})


def realif(
    archives: list[str],
    panels: list[str],
    latest: dict[str, str],
    *,
    public_count: int,
    restricted_count: int,
) -> list[Row]:
    fixtures = [fixture for path in panels for fixture in json.loads(pinned_json(path))["fixtures"]]
    if len(fixtures) != 50:
        raise ValueError("RealIF exclusion requires the sealed 50-fixture panel")
    panel_tasks = [task_from_json(json.dumps(fixture["spec"]["task"]), "RealIF panel") for fixture in fixtures]
    heldout_ids = {task.id for task in panel_tasks}
    heldout_context = {key for task in panel_tasks for key in _panel_keys(task).exact}
    histories: dict[str, dict[str, Row]] = defaultdict(dict)
    for path in archives:
        private = "/private/" in path
        for line in pinned_json(path).splitlines():
            item = json.loads(line)
            accepted = item["reviewed"]
            domain = accepted["domain"]
            if item["taskforge_controls_verified"] is not True or domain not in REALIF_DOMAINS:
                raise ValueError("RealIF accepted row is missing verified controls or a declared domain")
            raw = json.dumps(accepted["task"], ensure_ascii=False)
            if stored_task_digest(raw) != item["task_sha256"]:
                raise ValueError("RealIF accepted task digest changed")
            task = task_from_json(raw, "RealIF")
            version = item["task_sha256"]
            source = "realif-restricted" if private else "realif-public"
            task = bind_realif_machines(task, private=private)
            histories[task.id][version] = Row(task, task.model_dump_json(), "realif", domain, source)
    counts: Counter[str] = Counter()
    for task_id, versions in histories.items():
        sources = {row.source for row in versions.values()}
        if len(sources) != 1:
            raise ValueError("RealIF accepted ID is ambiguous between privacy tiers")
        if latest.get(task_id) not in versions:
            raise ValueError("RealIF latest acceptance digest is absent from the sealed archive")
        counts.update(sources)
    if (
        counts != {"realif-public": public_count, "realif-restricted": restricted_count}
        or histories.keys() != latest.keys()
    ):
        raise ValueError("RealIF archives and latest maps must match the pinned cohort counts")
    if len(heldout_ids) != 50:
        raise ValueError("The sealed RealIF panel contains duplicate fixture IDs")
    selected = []
    for task_id, versions in sorted(histories.items()):
        if task_id in heldout_ids:
            continue
        row = versions[latest[task_id]]
        if heldout_context.isdisjoint(_panel_keys(row.task).exact):
            selected.append(row)
    return selected


def atlas(path: str, part: str, source: str, rows: int, digest: str) -> Iterator[Row]:
    verify_parquet(path, digest)
    count = 0
    for item in _parquet_rows(StoragePath(path), "task_json", "intended_use"):
        if item["intended_use"] != "train":
            raise ValueError(f"{source} must contain admitted training rows")
        count += 1
        raw = item["task_json"]
        task = task_from_json(raw, source)
        constraints = ()
        if part == "ordinality":
            family = task.labels["task_type"]
            if family not in ORDINALITY_TYPES:
                raise ValueError("Ordinality row has an unknown task type")
        elif part == "cascade-if":
            spec = verifyit_spec(task.grader) if isinstance(task.grader, VerifyitGrader) else None
            if not isinstance(spec, IfevalSpec) or not spec.constraints:
                raise ValueError("Cascade component must use a supported admitted IF verifier")
            constraints = tuple(dict.fromkeys(check.name.split(":", 1)[0] for check in spec.constraints))
            family = constraints[0]
        else:
            family = source
        yield Row(task, raw, part, family, source, constraints)
    if count != rows:
        raise ValueError(f"{source} expected {rows} pinned rows, read {count}")


def keys(row: Row) -> set[tuple[str, str]]:
    panel = _panel_keys(row.task)
    prompt = panel.exact if row.part in {"ordinality", "taskforge-swe"} and row.family != "ifbench" else panel.exclusion
    return {*prompt, ("contract", deduplication_key(row.task))}


def unique(rows: Iterable[Row], taken: set[tuple[str, str]], skipped: Counter) -> Iterator[Row]:
    for row in rows:
        identity = keys(row)
        if taken.isdisjoint(identity):
            taken.update(identity)
            yield row
        else:
            skipped[row.source] += 1


def capped(rows: Iterable[Row], share: Fraction) -> list[Row]:
    families: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        families[row.family].append(row)
    capacity = int(sum(map(len, families.values())) * share)
    while (next_capacity := int(sum(min(len(items), capacity) for items in families.values()) * share)) < capacity:
        capacity = next_capacity
    if not capacity:
        raise ValueError("An admitted mixture part cannot meet its family cap")
    return [
        row
        for _, items in sorted(families.items())
        for row in sorted(items, key=lambda row: seeded_order(row.task.id, SEED))[:capacity]
    ]


def cascade_sample(rows: Iterable[Row]) -> list[Row]:
    """Limit every constraint family, including secondary constraints in a prompt."""
    selected = []
    counts: Counter[str] = Counter()
    for row in sorted(rows, key=lambda item: seeded_order(item.task.id, SEED)):
        if any(counts[family] >= CASCADE_TRAINING_ROWS // 3 for family in row.constraint_families):
            continue
        counts.update(row.constraint_families)
        selected.append(row)
        if len(selected) == CASCADE_TRAINING_ROWS:
            return selected
    raise ValueError("The admitted Cascade pool cannot meet the requested diversity and size")


def publish(rows: list[Row], output: str, version: str, skipped: Counter) -> dict:
    with TemporaryDirectory(prefix="snowball-followup-selection-") as temporary:
        directory = Path(temporary)
        validation = []
        for part, count in VALIDATION_QUOTAS.items():
            population, sample = seeded_sample(
                (row for row in rows if row.part == part),
                size=count,
                key=lambda row: seeded_order(row.task.id, SEED),
            )
            if population <= count:
                raise ValueError(f"Validation would exhaust the {part} training pool")
            validation.extend(row.record() for row in sample)
        training = [row.record() for row in rows]
        training_counts = Counter((row.part, row.batch_family, row.family) for row in rows)
        part_counts = Counter(row.part for row in rows)
        batch_counts = Counter(row.batch_family for row in rows)
        families = []
        for (part, stratum, family), count in sorted(training_counts.items()):
            share = Fraction(count, batch_counts[stratum]) * 3 * BATCH_SHARES[stratum]
            if share > Fraction(1, 3):
                raise ValueError(f"Family exceeds one third of its third: {part}/{family}")
            families.append({"part": part, "family": family, "rows": count, "share_of_third": float(share)})
        if set(batch_counts) != BATCH_SHARES.keys():
            raise ValueError("The selection needs a training pool in every mixture part")
        for filename, records in (
            (TRAIN_FILENAME, training),
            (VALIDATION_FILENAME, validation),
            (FULL_VALIDATION_FILENAME, validation),
        ):
            write_parquet_file(iter(records), str(directory / filename), schema=TASK_SCHEMA)
        write_parquet_file(
            (_active_selection_row(row).model_dump(mode="json") for row in training),
            str(directory / TASK_MANIFEST_FILENAME),
            schema=TASK_MANIFEST_SCHEMA,
        )
        recipe = {
            "heldout": [],
            "seed": SEED,
            "batch_shares": {part: str(share) for part, share in BATCH_SHARES.items()},
        }
        cohort = {
            "selection_strata": (
                SelectionDefinition(
                    name="snowball-v025-followup",
                    version=version,
                    sampling="admitted TaskSpecs and seeded family caps",
                    task_files=(TRAIN_FILENAME,),
                    active_files=(TRAIN_FILENAME,),
                ).model_dump(mode="json")
            ),
            "recipe": recipe,
            "training_rows": len(training),
            "training_family_counts": dict(batch_counts),
            "validation_rows": len(validation),
            "full_validation_rows": len(validation),
            "curriculum_validation": {
                "sampling": "seeded random sample of training, stratified by batch share",
                "seed": SEED,
                "quotas": VALIDATION_QUOTAS,
                "task_ids": [json.loads(row[TASK_SPEC_COLUMN])["id"] for row in validation],
            },
        }
        _publish_selection(directory, output, (TRAIN_FILENAME, VALIDATION_FILENAME, FULL_VALIDATION_FILENAME), cohort)
        return {
            "population": len(rows),
            "validation_rows": len(validation),
            "validation_parts": VALIDATION_QUOTAS,
            "training_parts": dict(part_counts),
            "realif_expected_epochs": (TRAINING_UPDATES * PROMPT_GROUPS // 6) / part_counts["realif"],
            "realif_epochs_by_stratum": {
                part: float(TRAINING_UPDATES * PROMPT_GROUPS * BATCH_SHARES[part] / batch_counts[part])
                for part in ("realif-coding", "realif-other")
            },
            "training_families": families,
            "cascade_constraint_family_counts": dict(
                Counter(family for row in rows if row.part == "cascade-if" for family in row.constraint_families)
            ),
            "duplicates_removed": dict(skipped),
            "grader_kinds": dict(Counter(_grader_kind(row.task).value for row in rows)),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taskforge", required=True)
    parser.add_argument("--taskforge-digest", default=TASKFORGE_DIGEST)
    parser.add_argument(
        "--taskforge-counts", nargs=2, type=int, default=TASKFORGE_PHASE_COUNTS, metavar=("AGENTIC", "CHAT")
    )
    parser.add_argument("--ordinality", required=True)
    parser.add_argument("--swe", required=True)
    parser.add_argument("--realif", action="append", required=True)
    parser.add_argument("--realif-latest", action="append", default=[])
    parser.add_argument("--realif-counts", nargs=2, type=int, default=REALIF_COUNTS, metavar=("PUBLIC", "RESTRICTED"))
    parser.add_argument("--panel", action="append", required=True)
    parser.add_argument("--cascade", nargs=3, metavar=("URI", "ROWS", "SHA256"))
    parser.add_argument("--output")
    parser.add_argument("--version")
    args = parser.parse_args()
    paths = [args.taskforge, args.ordinality, args.swe, *args.realif, *args.realif_latest, *args.panel]
    if args.cascade:
        paths.append(args.cascade[0])
    if args.output:
        paths.append(args.output)
    if "IRIS_OUTPUT_DIR" not in os.environ or any(not path.startswith(REGION) for path in paths):
        parser.error("Use only East 08A paths from the regional task")
    if args.output and ("/private/" not in args.output or not args.version or not args.cascade):
        parser.error("Publishing needs an admitted Cascade file, an immutable version and a restricted output")
    if len(args.realif) != 2 or len(args.panel) != 2:
        parser.error("Use both accepted RealIF archives and both partitions of the sealed panel")
    roster = taskforge(
        args.taskforge,
        args.taskforge_digest,
        agentic_count=args.taskforge_counts[0],
        chat_count=args.taskforge_counts[1],
    )
    taken = {key for row in roster for key in keys(row)}
    skipped = Counter()
    latest = {}
    latest_archives = set()
    for path in args.realif_latest:
        index = json.loads(pinned_json(path))
        archive_sha = Path(path).stem.removeprefix("latest-accepted-versions-").split("-sha256-", 1)[0]
        latest_archives.add(archive_sha)
        entries = index["latest_accepted"]
        if latest.keys() & entries.keys():
            raise ValueError("RealIF latest acceptance indexes overlap across privacy tiers")
        latest.update((task_id, entry["task_sha256"]) for task_id, entry in entries.items())
    if latest_archives != {Path(path).stem.removeprefix("sha256-") for path in args.realif}:
        raise ValueError("RealIF latest acceptance indexes must cover both sealed archives")
    realif_rows = realif(
        args.realif, args.panel, latest, public_count=args.realif_counts[0], restricted_count=args.realif_counts[1]
    )
    if any(not taken.isdisjoint(keys(row)) for row in realif_rows):
        raise ValueError("An accepted RealIF task overlaps a retained TaskForge task")
    taken.update(key for row in realif_rows for key in keys(row))
    ordinal = capped(
        unique(atlas(args.ordinality, "ordinality", "ordinality", 5585, ORDINALITY_DIGEST), taken, skipped),
        Fraction(3, 10),
    )
    swe = sorted(
        unique(atlas(args.swe, "taskforge-swe", "swe-rebench", 7207, SWE_DIGEST), taken, skipped),
        key=lambda row: seeded_order(row.task.id, SEED),
    )[:SWE_TRAINING_ROWS]
    native_swe = []
    for row in swe:
        if isinstance(row.task.grader, NoGrader):
            task = sealed_task(row.raw).task
            row = Row(task, task.model_dump_json(), row.part, row.family, row.source)
        if isinstance(row.task.grader, NoGrader):
            raise ValueError("Selected SWE-rebench task has no executable verifier")
        native_swe.append(row)
    cascade = []
    if args.cascade:
        path, count, digest = args.cascade
        cascade = cascade_sample(unique(atlas(path, "cascade-if", "cascade-if", int(count), digest), taken, skipped))
    rows = [*roster, *realif_rows, *ordinal, *native_swe, *cascade]
    if len({row.task.id for row in rows}) != len(rows):
        raise ValueError("The admitted training population has duplicate delivery IDs")
    report = {
        "admitted_parts": dict(Counter(row.part for row in rows)),
        "families": sorted((*key, count) for key, count in Counter((row.part, row.family) for row in rows).items()),
        "duplicates_removed": dict(skipped),
        "grader_kinds": dict(Counter(_grader_kind(row.task).value for row in rows)),
    }
    if args.output:
        report = publish(rows, args.output, args.version, skipped)
    print("MIXTURE_RECEIPT", json.dumps(report))


if __name__ == "__main__":
    main()
