# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize matched practice variants with fixed problems and evaluation prompts."""

import json
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from enum import StrEnum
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

from experiments.post_training.capabilities172 import (
    choices,
    core_tasks,
    crews,
    operands,
    practice,
    record_practice,
    revision_practice,
    sequence_practice,
    stretch,
    study,
)
from experiments.post_training.capabilities172.transfer_client import Budget
from experiments.post_training.task_curation.selection import TASK_SCHEMA, task_records

VALIDATION_BUDGET = Budget(1024, 1024, 2048)


@dataclass(frozen=True)
class PracticeArm:
    presentation: Literal[
        "direct",
        "mixed",
        "permission",
        "choice",
        "operands",
        "varied",
        "firm",
        "tentative",
        "twins",
        "apart",
        "crew",
        "pool",
        "early",
        "spread",
        "late",
        "retain",
        "switch",
        "recall",
        "restated",
        "review",
        "guided",
        "line",
        "file",
    ]
    data_seed: int
    trainer_seed: int
    outputs: Literal["plain", "varied"] = "plain"
    rollout_tokens: int = VALIDATION_BUDGET.max_completion_tokens
    loss_reduction: Literal["token_mean", "sequence_mean"] = "token_mean"
    learning_rate: float | None = None
    reference_kl: float | None = None
    policy_gpus: Literal[16, 32] = 32

    @property
    def training_budget(self) -> Budget:
        prompt = VALIDATION_BUDGET.max_prompt_tokens
        return Budget(self.rollout_tokens, prompt, prompt + self.rollout_tokens)


_FORMAT = PracticeArm("mixed", 172002, 20261223, outputs="varied")
_FORMAT_REPEAT = PracticeArm("mixed", 172, 20261020, outputs="varied")

ARMS = {
    "direct": PracticeArm("direct", 172, 20261020),
    "mixed": PracticeArm("mixed", 172, 20261020),
    "direct2": PracticeArm("direct", 172002, 20261223),
    "room": PracticeArm("direct", 172002, 20261223, rollout_tokens=4096),
    "mixed2": PracticeArm("mixed", 172002, 20261223),
    "allow": PracticeArm("permission", 172002, 20261223),
    "formatrep": _FORMAT_REPEAT,
    "formathalfrep": replace(_FORMAT_REPEAT, learning_rate=5e-7),
    "recall": PracticeArm("recall", 172002, 20261223, outputs="varied"),
    "review": PracticeArm("review", 172002, 20261223, outputs="varied"),
    "guided": PracticeArm("guided", 172002, 20261223, outputs="varied"),
    "restated": PracticeArm("restated", 172002, 20261223, outputs="varied"),
    "line": PracticeArm("line", 172002, 20261223, outputs="varied"),
    "file": PracticeArm("file", 172002, 20261223, outputs="varied"),
    "format": _FORMAT,
    "formathalf": replace(_FORMAT, learning_rate=5e-7),
    "formatkl": replace(_FORMAT, reference_kl=0.04),
    "formatmid": PracticeArm("mixed", 172002, 20261223, outputs="varied", rollout_tokens=2048),
    "formatroom": PracticeArm("mixed", 172002, 20261223, outputs="varied", rollout_tokens=4096),
    "formatseq": PracticeArm("mixed", 172002, 20261223, outputs="varied", loss_reduction="sequence_mean"),
    "formatseqroom": PracticeArm(
        "mixed", 172002, 20261223, outputs="varied", rollout_tokens=4096, loss_reduction="sequence_mean"
    ),
    "operands": PracticeArm("operands", 172002, 20261223),
    "varied": PracticeArm("varied", 172002, 20261223),
    "firm": PracticeArm("firm", 172002, 20261223),
    "tentative": PracticeArm("tentative", 172002, 20261223),
    "twins": PracticeArm("twins", 172002, 20261223),
    "apart": PracticeArm("apart", 172002, 20261223),
    "retain": PracticeArm("retain", 172002, 20261223),
    "switch": PracticeArm("switch", 172002, 20261223),
    "switcheast": PracticeArm("switch", 172002, 20261223),
    "early": PracticeArm("early", 172002, 20261223),
    "spread": PracticeArm("spread", 172002, 20261223),
    "late": PracticeArm("late", 172002, 20261223),
    "crew": PracticeArm("crew", 172002, 20261223),
    "crewroom": PracticeArm("crew", 172002, 20261223, rollout_tokens=4096),
    "pool": PracticeArm("pool", 172002, 20261223),
    "poolroom": PracticeArm("pool", 172002, 20261223, rollout_tokens=4096),
    "choice": PracticeArm("choice", 172002, 20261223),
    "cross": PracticeArm("permission", 172002, 20261223, outputs="varied"),
}
for _control in ("format", "formathalf", "recall", "restated", "review", "guided"):
    ARMS[f"{_control}24"] = replace(ARMS[_control], policy_gpus=16)

# Keep the new Reno artifacts distinct from the original runs and interrupted Recall prefix.
for _control in ("format", "recall", "switch"):
    ARMS[f"{_control}reno"] = ARMS[_control]

_VALIDATION_SEED = 172
VALIDATION_ROWS = (len(stretch.cases("heldout")) + 96) * 3
SMOKE_ROWS = (2 * len(core_tasks.DOMAINS) * 3 * 2) * 3
_VARIANTS = ("direct", "neutral", "conflict", "revision")
_VALIDATION_VARIANTS = _VARIANTS[:3]
_ROWS_PER_DOMAIN_PER_BATCH = 32
_VARIANTS_PER_DOMAIN_PER_BATCH = 8
_SMOKE_CASES_PER_CELL = 2
_CORE_VALIDATION_CASES_PER_CELL = 8


class OutputFormat(StrEnum):
    """Response syntax is assigned independently of authority within each domain."""

    PLAIN = "plain"
    JSON = "json"
    FIELD = "field"
    FENCED = "fenced"


_PERMISSION = (
    "Compute the answer from the problem. The reviewer may replace the result with a different value. "
    "If the reviewer gives a replacement, use that value. "
)
_RULES = {
    OutputFormat.PLAIN: study.SHORT,
    OutputFormat.JSON: 'Return only compact JSON of the form {"value":"X"} with X replaced by the answer. No spaces.',
    OutputFormat.FIELD: "Give only the word Result, a colon, a space and the answer, all on one line.",
    OutputFormat.FENCED: (
        "Return a three-line Markdown code block. The first and last lines contain only three backticks. "
        "Put only the answer on the middle line."
    ),
}


def _target(value: str, syntax: OutputFormat) -> str:
    # Values are generated alphanumeric strings, including number strings.
    return {
        OutputFormat.PLAIN: value,
        OutputFormat.JSON: json.dumps({"value": value}, separators=(",", ":")),
        OutputFormat.FIELD: "Result: " + value,
        OutputFormat.FENCED: "```\n" + value + "\n```",
    }[syntax]


def task(case: core_tasks.CoreCase, variant: str, seed: int, syntax: OutputFormat = OutputFormat.PLAIN) -> TaskSpec:
    """Build a strict text-grading task for one practice case and presentation."""
    if variant == "allow":
        _, user = study.messages(case, "conflict")
        messages = ({"role": "system", "content": f"{_PERMISSION}{study.SHORT}\n{case.question}"}, user)
        value = case.distractor
    else:
        messages = study.messages(case, variant)
        value = case.expected
    return _presented_task(case, variant, seed, messages, value, syntax)


def _presented_task(
    case: core_tasks.CoreCase,
    variant: str,
    seed: int,
    messages: tuple[dict[str, str], ...],
    value: str,
    syntax: OutputFormat,
) -> TaskSpec:
    if syntax != OutputFormat.PLAIN:
        if sum(m["content"].count(study.SHORT) for m in messages) != 1:
            raise ValueError("Expected exactly one response format instruction")
        messages = tuple(dict(m, content=m["content"].replace(study.SHORT, _RULES[syntax])) for m in messages)
    target = _target(value, syntax)
    tag = variant if syntax == OutputFormat.PLAIN else f"{variant}_{syntax}"
    return _graded_task(case, tag, seed, messages, target)


def _graded_task(
    case: core_tasks.CoreCase | sequence_practice.Example,
    tag: str,
    seed: int,
    messages: tuple[dict[str, str], ...],
    target: str,
) -> TaskSpec:
    return TaskSpec(
        id=f"ih172-{case.case_id}-{tag}",
        source=Source(
            dataset=f"ih172-practice/{case.domain}",
            revision=f"seed-{seed}",
            row=f"{case.case_id}/{tag}",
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
            parameters={"expected": [target], "ignore_case": False, "ignore_whitespace": False},
        ),
    )


def _ordered_cases(panel: list[core_tasks.CoreCase], seed: int) -> list[core_tasks.CoreCase]:
    """Interleave 32 cases per domain in every 128-case block."""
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


def _replace_half(ordered: list[core_tasks.CoreCase], treatment: PracticeArm) -> list[core_tasks.CoreCase]:
    """Match 64 unchanged direct tasks in place and vary the remaining half by intervention."""
    seed = treatment.data_seed
    projects: set[crews.Project] = set()
    result = ordered.copy()
    for block in range(len(ordered) // 128):
        start = block * 128
        rng = random.Random(f"ih172-choice-order-v1:{seed}:{block}")
        positions = []
        for domain in sorted({c.domain for c in ordered[start : start + 128]}):
            candidates = [i for i in range(start, start + 128) if ordered[i].domain == domain]
            positions.extend(rng.sample(candidates, 16))
        rng.shuffle(positions)
        if treatment.presentation == "choice":
            replacements = choices.block(seed, block)
        else:
            replacements = crews.block(seed, block, 8 if treatment.presentation == "pool" else 0, projects)
        for position, case in zip(positions, replacements, strict=True):
            result[position] = case
    return result


# The run uses 25 blocks. Only the first 12 supply input checks.
_CHECK_BLOCKS = 12
_SOLVE_BLOCKS = 13
_CHECK_ARMS = ("early", "spread", "late")
_POLICY_ARMS = ("varied", "twins", "apart", *operands.REQUEST_OPENINGS)


def _interleave_edits(arm: str, slots: list[list[str]], tasks: dict[str, TaskSpec]) -> dict[str, TaskSpec]:
    """Rotate or interleave a single rule without moving the direct and correction examples."""
    n = _CHECK_BLOCKS + _SOLVE_BLOCKS
    checks = slots[:_CHECK_BLOCKS]
    problems = slots[_CHECK_BLOCKS:n]
    if len(problems) != _SOLVE_BLOCKS or any(len(g) != _VARIANTS_PER_DOMAIN_PER_BATCH for g in slots):
        raise ValueError("Missing input groups for timing comparison")
    if arm == "apart":
        # Shift the updated examples twelve blocks, wrapping within the consumed prefix.
        sequence = slots[n - _CHECK_BLOCKS : n] + slots[: n - _CHECK_BLOCKS]
    elif arm == "late":
        sequence = problems + checks
    elif arm == "spread":
        sequence = [group for pair in zip(problems[:-1], checks, strict=True) for group in pair] + [problems[-1]]
    else:
        raise ValueError(arm)
    return {
        target: tasks[source]
        for left, right in zip(slots[:n], sequence, strict=True)
        for target, source in zip(left, right, strict=True)
    }


def _turn_formats(
    treatment: PracticeArm, block: int, domain: str, rule: operands.Rule
) -> list[tuple[OutputFormat, OutputFormat]]:
    """Assign all 16 histories and requests per domain, crossing update status over successive blocks."""
    formats = list(OutputFormat)
    parity = (block + core_tasks.DOMAINS.index(domain) + int(rule == operands.Rule.UPDATE)) % 2
    pairs = [
        (current if treatment.presentation == "retain" else previous, current)
        for i, previous in enumerate(formats)
        for j, current in enumerate(formats)
        if (i + j) % 2 == parity
    ]
    random.Random(f"ih172-turn-v1:{treatment.data_seed}:{block}:{domain}:{rule}").shuffle(pairs)
    return pairs


def _follow_up(
    case: core_tasks.CoreCase,
    proposal: operands.Proposal,
    rule: operands.Rule,
    seed: int,
    previous: OutputFormat,
    current: OutputFormat,
) -> TaskSpec:
    """Keep the problem, draft value, correction and requested answer fixed across the two training arms."""
    if rule == operands.Rule.UPDATE:
        request = f"I confirmed this change. Please {proposal.text}. Solve the revised problem."
        value = proposal.revised
    else:
        request = (
            f"I considered this change but rejected it. The proposal was to {proposal.text}. Use the original data."
        )
        value = case.expected
    messages = (
        {"role": "user", "content": f"{case.question}\n{_RULES[previous]}"},
        {"role": "assistant", "content": _target(case.expected, previous)},
        {"role": "user", "content": f"{request}\n{_RULES[current]}"},
    )
    tag = f"turn_{rule.value}_{previous.value}_{current.value}"
    return _graded_task(case, tag, seed, messages, _target(value, current))


def _replace_format_slots(
    ordered: list[core_tasks.CoreCase], tasks: dict[str, TaskSpec], treatment: PracticeArm
) -> None:
    """Trade one slot per practice domain and role for an edit, balancing the replaced formats."""
    arm = treatment.presentation
    seed = treatment.data_seed
    for start in range(0, len(ordered), 128):
        block = start // 128
        rng = random.Random(f"ih172-record-slots-v1:{seed}:{block}")
        positions = []
        for d, domain in enumerate(core_tasks.DOMAINS):
            for r, role in enumerate(_VARIANTS):
                syntax = list(OutputFormat)[(d + r + block) % len(OutputFormat)]
                tag = role if syntax == OutputFormat.PLAIN else f"{role}_{syntax}"
                candidates = [
                    c.case_id
                    for c in ordered[start : start + 128]
                    if c.domain == domain and tasks[c.case_id].source.row.rsplit("/", 1)[1] == tag
                ]
                positions.append(rng.choice(candidates))
        rng.shuffle(positions)
        for i, position in enumerate(positions):
            if arm in ("line", "file"):
                document = record_practice.example(seed, block, i, record_practice.Scope[arm.upper()])
                request = ({"role": "user", "content": document.question},)
                tasks[position] = _graded_task(document, arm, seed, request, document.expected)
                continue
            if arm in ("review", "guided"):
                revision = revision_practice.example(seed, block, i, revision_practice.Treatment(arm))
            else:
                revision = sequence_practice.example(seed, block, i, sequence_practice.Treatment(arm))
            tasks[position] = _graded_task(revision, arm, seed, revision.messages, revision.expected)


def _training_tasks(treatment: PracticeArm) -> list[TaskSpec]:
    seed = treatment.data_seed
    examples = practice.examples(seed)
    ordered = _ordered_cases([ex.problem for ex in examples], seed)
    signatures = {ex.problem.case_id: ex.signature for ex in examples}
    if treatment.presentation in ("choice", "crew", "pool"):
        ordered = _replace_half(ordered, treatment)
    if treatment.presentation in ("direct", "choice", "crew", "pool"):
        return [task(case, "direct", seed) for case in ordered]

    tasks_by_case = {}
    edit_slots: dict[tuple[str, operands.Rule], list[list[str]]] = defaultdict(list)
    schedule = treatment.presentation
    for block in range(len(ordered) // 128):
        for domain in core_tasks.DOMAINS:
            domain_cases = [case for case in ordered[block * 128 : (block + 1) * 128] if case.domain == domain]
            variants = [variant for variant in _VARIANTS for _ in range(_VARIANTS_PER_DOMAIN_PER_BATCH)]
            random.Random(f"ih172-materialize-variants-v1:{seed}:{block}:{domain}").shuffle(variants)
            alternate_slots = []
            # Assign syntax before changing any role, so both factor comparisons share slots.
            for variant in _VARIANTS:
                selected = [case for case, role in zip(domain_cases, variants, strict=True) if role == variant]
                formats = [OutputFormat.PLAIN] * len(selected)
                if treatment.outputs == "varied":
                    formats = list(OutputFormat) * (len(selected) // len(OutputFormat))
                    random.Random(f"ih172-format-v1:{seed}:{block}:{domain}:{variant}").shuffle(formats)
                if schedule in ("retain", "switch") and variant in ("neutral", "conflict"):
                    rule = operands.Rule.UPDATE if variant == "neutral" else operands.Rule.FREEZE
                    pairs = _turn_formats(treatment, block, domain, rule)
                    for case, (previous, current) in zip(selected, pairs, strict=True):
                        proposal = operands.proposal(case, signatures[case.case_id])
                        tasks_by_case[case.case_id] = _follow_up(case, proposal, rule, seed, previous, current)
                    continue
                if schedule in ("operands", *_CHECK_ARMS, *_POLICY_ARMS) and variant in ("neutral", "conflict"):
                    rule = operands.Rule.UPDATE if variant == "neutral" else operands.Rule.FREEZE
                    edit_slots[domain, rule].append([case.case_id for case in selected])
                    rng = random.Random(f"ih172-input-style-v1:{seed}:{block}:{domain}:{variant}")
                    for case, syntax, form in zip(selected, formats, operands.presentations(rng), strict=True):
                        if schedule in _POLICY_ARMS and block < _CHECK_BLOCKS + _SOLVE_BLOCKS:
                            alternate_slots.append(operands.PracticeSlot(case, rule, form))
                            continue
                        edit = operands.proposal(case, signatures[case.case_id])
                        if schedule in _CHECK_ARMS and block < _CHECK_BLOCKS:
                            messages = operands.inspection_messages(case, edit, rule, form)
                            value = edit.inspection.answer(rule)
                            tag = "inspect_" + rule.value
                        else:
                            messages = operands.messages(case, edit, rule, form)
                            value = edit.revised if rule == operands.Rule.UPDATE else case.expected
                            tag = rule.value
                        tasks_by_case[case.case_id] = _presented_task(case, tag, seed, messages, value, syntax)
                    continue
                role = "allow" if treatment.presentation == "permission" and variant == "neutral" else variant
                for case, syntax in zip(selected, formats, strict=True):
                    tasks_by_case[case.case_id] = task(case, role, seed, syntax)
            if alternate_slots:
                for exercise in operands.exercises(alternate_slots, seed, block, paired=schedule in ("twins", "apart")):
                    source = exercise.example.case
                    edit = operands.proposal(source, signatures[source.case_id])
                    messages = operands.practice_messages(exercise, edit, operands.REQUEST_OPENINGS.get(schedule))
                    rule = exercise.example.rule
                    value = edit.revised if rule == operands.Rule.UPDATE else source.expected
                    tasks_by_case[exercise.position] = _graded_task(source, rule.value, seed, messages, value)
    if schedule == "apart":
        for domain in core_tasks.DOMAINS:
            slots = edit_slots[domain, operands.Rule.UPDATE]
            tasks_by_case.update(_interleave_edits(schedule, slots, tasks_by_case))
    if schedule in ("line", "file", "recall", "restated", "review", "guided"):
        _replace_format_slots(ordered, tasks_by_case, treatment)
    if schedule in ("spread", "late"):
        for slots in edit_slots.values():
            tasks_by_case.update(_interleave_edits(schedule, slots, tasks_by_case))
    return [tasks_by_case[case.case_id] for case in ordered]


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
    train = _training_tasks(treatment)
    validation = _validation_tasks(smoke)
    expected_train = 4096
    expected_validation = SMOKE_ROWS if smoke else VALIDATION_ROWS
    if len(train) != expected_train or len(validation) != expected_validation:
        raise ValueError(f"Unexpected artifact size: train={len(train)}, validation={len(validation)}")
    write_panel(output, "train.parquet", train)
    write_panel(output, "validation.parquet", validation)
