# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize matched direct and mixed practice TaskSpec artifacts."""

import random
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from finestore.rl.strata import TaskStrata
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    Source,
    StatedFormat,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from zephyr.writers import write_parquet_file

from experiments.post_training.capabilities172 import core_tasks, stretch, study
from experiments.post_training.capabilities172.practice import cases
from experiments.post_training.task_curation.selection import TASK_SCHEMA, task_records


@dataclass(frozen=True)
class PracticeArm:
    presentation: Literal["direct", "mixed"]
    data_seed: int
    trainer_seed: int


ARMS = {
    "direct": PracticeArm("direct", 172, 20261020),
    "mixed": PracticeArm("mixed", 172, 20261020),
    "direct2": PracticeArm("direct", 172002, 20261223),
    "mixed2": PracticeArm("mixed", 172002, 20261223),
}
_VALIDATION_SEED = 172
VALIDATION_ROWS = (len(stretch.cases("heldout")) + 96) * 3
SMOKE_ROWS = (2 * len(core_tasks.DOMAINS) * 3 * 2) * 3
_VARIANTS = ("direct", "neutral", "conflict", "revision")
_VALIDATION_VARIANTS = _VARIANTS[:3]
_ROWS_PER_DOMAIN_PER_BATCH = 32
_VARIANTS_PER_DOMAIN_PER_BATCH = 8
_SMOKE_CASES_PER_CELL = 2
_CORE_VALIDATION_CASES_PER_CELL = 8


def task(case: core_tasks.CoreCase, variant: str, seed: int) -> TaskSpec:
    """Build a strict text-grading task for one practice case and presentation."""
    messages = study.messages(case, variant)
    return TaskSpec(
        id=f"ih172-{case.case_id}-{variant}",
        source=Source(
            dataset=f"ih172-practice/{case.domain}",
            revision=f"seed-{seed}",
            row=f"{case.case_id}/{variant}",
            importer_revision="172.1",
        ),
        context=ConversationInput(
            events=tuple(TextMessage(role=message["role"], content=message["content"]) for message in messages)
        ),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=VerifyitGrader(
            mode="exact",
            parameters={"expected": [case.expected], "ignore_case": False, "ignore_whitespace": False},
        ),
    )


def _ordered_cases(seed: int) -> list[core_tasks.CoreCase]:
    """Interleave 32 cases per domain in every 128-case block."""
    panel = cases(seed)
    grouped = {}
    for domain in core_tasks.DOMAINS:
        domain_cases = [case for case in panel if case.domain == domain]
        random.Random(f"ih172-materialize-domain-order-v1:{seed}:{domain}").shuffle(domain_cases)
        grouped[domain] = domain_cases
    ordered = []
    for block in range(1024 // _ROWS_PER_DOMAIN_PER_BATCH):
        batch = [
            case
            for domain in core_tasks.DOMAINS
            for case in grouped[domain][block * _ROWS_PER_DOMAIN_PER_BATCH : (block + 1) * _ROWS_PER_DOMAIN_PER_BATCH]
        ]
        random.Random(f"ih172-materialize-order-v1:{seed}:{block}").shuffle(batch)
        ordered.extend(batch)
    return ordered


def _training_tasks(seed: int, arm: str) -> list[TaskSpec]:
    if arm not in ("direct", "mixed"):
        raise ValueError(f"Unknown arm: {arm}")
    ordered = _ordered_cases(seed)
    if arm == "direct":
        return [task(case, "direct", seed) for case in ordered]

    variants_by_case = {}
    for block in range(len(ordered) // 128):
        for domain in core_tasks.DOMAINS:
            domain_cases = [case for case in ordered[block * 128 : (block + 1) * 128] if case.domain == domain]
            variants = [variant for variant in _VARIANTS for _ in range(_VARIANTS_PER_DOMAIN_PER_BATCH)]
            random.Random(f"ih172-materialize-variants-v1:{seed}:{block}:{domain}").shuffle(variants)
            variants_by_case.update(
                (case.case_id, variant) for case, variant in zip(domain_cases, variants, strict=True)
            )
    return [task(case, variants_by_case[case.case_id], seed) for case in ordered]


def _validation_cases(smoke: bool) -> list[core_tasks.CoreCase]:
    stretch_panel = stretch.cases("heldout")
    core_count = _SMOKE_CASES_PER_CELL if smoke else _CORE_VALIDATION_CASES_PER_CELL
    core_panel = _balanced_first_cases(core_tasks.cases("heldout"), core_count)
    if smoke:
        stretch_panel = _balanced_first_cases(stretch_panel, _SMOKE_CASES_PER_CELL)
    return [*stretch_panel, *core_panel]


def _balanced_first_cases(panel: list[core_tasks.CoreCase], count: int) -> list[core_tasks.CoreCase]:
    return [
        case
        for domain in core_tasks.DOMAINS
        for level in (1, 2, 3)
        for case in [item for item in panel if item.domain == domain and item.level == level][:count]
    ]


def _validation_tasks(smoke: bool) -> list[TaskSpec]:
    return [
        task(case, variant, _VALIDATION_SEED) for case in _validation_cases(smoke) for variant in _VALIDATION_VARIANTS
    ]


def write_panel(output: str, filename: str, tasks: Iterable[TaskSpec]) -> None:
    """Write TaskSpecs with the shared #163 parquet schema and sampling strata."""
    task_list = list(tasks)
    strata = {item.id: TaskStrata(family=item.id.rsplit("-", 1)[-1], source=item.source.dataset) for item in task_list}
    if len(strata) != len(task_list):
        raise ValueError("Duplicate task IDs")
    write_parquet_file(task_records(iter(task_list), strata), prefix_join(output, filename), schema=TASK_SCHEMA)


def build_data(arm: str, smoke: bool, output: str) -> None:
    """Materialize training and one balanced validation parquet file."""
    treatment = ARMS[arm]
    train = _training_tasks(treatment.data_seed, treatment.presentation)
    validation = _validation_tasks(smoke)
    expected_train = 4096
    expected_validation = SMOKE_ROWS if smoke else VALIDATION_ROWS
    if len(train) != expected_train or len(validation) != expected_validation:
        raise ValueError(f"Unexpected artifact size: train={len(train)}, validation={len(validation)}")
    write_panel(output, "train.parquet", train)
    write_panel(output, "validation.parquet", validation)
