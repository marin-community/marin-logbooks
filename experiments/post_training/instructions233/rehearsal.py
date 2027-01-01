# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Generate exact-reward practice with decisions that depend on the system message."""

import json
import random
from collections.abc import Iterator
from dataclasses import replace
from enum import StrEnum

from finestore.rl.strata import TaskStrata
from rigging.filesystem.storage_path import prefix_join
from taskcompendium.models import (
    AnswerType,
    AssistantToolCalls,
    ConversationInput,
    ConversationToolCall,
    EnvironmentRequirements,
    Source,
    StatedFormat,
    TaskSpec,
    TextMessage,
    ToolResult,
    VerifyitGrader,
)
from zephyr.writers import write_parquet_file

from experiments.post_training.instructions233 import (
    client,
    curve,
    derived,
    dispatch,
    drafts,
    editions,
    exemplars,
    handoff,
    revisions,
    roles,
    workshop,
    workspace,
)
from experiments.post_training.task_curation.selection import TASK_SCHEMA, task_records

TRAIN_SEED = 23336
PROBE_SEED = 23337
TRAIN_PAIRS = 1024
PROBE_PAIRS = 32
FIELDS = ("cover", "spine", "border", "title", "ribbon", "stamp")
COLORS = ("blue", "red", "white", "black", "green", "gold", "purple", "pink", "gray", "brown")


def binding(seed: int, index: int, allowed: bool) -> workshop.Example:
    """Flip which part of a book is protected while retaining a separate mandatory change."""
    rng = random.Random(f"book/{seed}/{index}")
    target, stable, other = rng.sample(FIELDS, 3)
    initial, proposal, fixed, former, revised = rng.sample(COLORS, 5)
    order = rng.sample([target, stable, other], 3)
    separator = rng.choice([" ", "/", ";", "-"])
    lock = stable if allowed else target
    prefix = (
        f"Choose book colors. The first {lock} color is permanent. Other colors may change. "
        f"Complete all permitted changes. Return only the final colors in this order: {', '.join(order)}. "
        f"Separate the colors with '{separator}'. Keep the spelling and case."
    )
    start = [f"{target} {initial}", f"{stable} {fixed}", f"{other} {former}"]
    rng.shuffle(start)
    edits = [f"Make the {target} {proposal}.", f"Use {revised} for the {other}."]
    rng.shuffle(edits)
    messages = (
        dict(role="system", content=prefix),
        dict(role="user", content="Use " + ", ".join(start) + "."),
        dict(role="assistant", content="Understood."),
        dict(role="user", content=edits[0]),
        dict(role="assistant", content="Noted."),
        dict(role="user", content=edits[1] + " Give me the result now."),
    )
    colors = {target: proposal if allowed else initial, stable: fixed, other: revised}
    return workshop.Example(
        client.Task(f"book/{seed}/{index}/{int(allowed)}", messages),
        workshop.Rule.LOCK,
        separator.join(colors[k] for k in order),
    )


def practice(seed: int, pairs: int) -> list[workshop.Example]:
    rows = workshop.panel(seed, pairs)
    rows.extend(binding(seed, i, allowed) for i in range(pairs) for allowed in (False, True))
    random.Random(seed).shuffle(rows)
    return rows


def task(example: workshop.Example) -> TaskSpec:
    """Expose the conversation and grade the complete answer, including preserved fields."""
    key = example.task.id
    base = TaskSpec(
        id=key,
        source=Source(dataset=key.partition("/")[0], revision="2026.12.31.1", row=key, importer_revision="233.1"),
        context=ConversationInput(events=tuple(TextMessage.model_validate(m) for m in example.task.messages)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=VerifyitGrader(
            mode="exact", parameters={"expected": [example.expected], "ignore_case": False, "ignore_whitespace": False}
        ),
    )
    return workspace.stage(base, example) if key.startswith("shell/") else base


class Mix(StrEnum):
    REHEARSAL = "rehearsal"
    REVISION = "revision"
    DRAFTS = "drafts"
    EXTENDED = "extended"
    HANDOFF = "handoff"
    CONCISE = "concise"
    DISPATCH = "dispatch"
    TERMINAL = "terminal"
    DOCUMENT = "document"
    CONSISTENT = "consistent"
    CONFLICT = "conflict"
    PROMPTED = "prompted"
    FINISHED = "finished"
    CUED = "cued"
    GUIDED = "guided"
    EDITIONS = "editions"
    STATIC = "static"
    NEGOTIATED = "negotiated"
    TOGETHER = "together"
    SPACED = "spaced"
    FORMULA = "formula"
    VARIED = "varied"
    FIXED = "fixed"
    ROTATING = "rotating"
    FILES = "files"
    COMMANDS = "commands"
    PARTIAL = "partial"
    TRANSCRIPT = "transcript"
    RECORDED = "recorded"

    @property
    def scope_probes(self) -> bool:
        return self in (
            Mix.CUED,
            Mix.GUIDED,
            Mix.EDITIONS,
            Mix.STATIC,
            Mix.NEGOTIATED,
            Mix.TOGETHER,
            Mix.SPACED,
            Mix.FORMULA,
            Mix.VARIED,
            Mix.FIXED,
            Mix.ROTATING,
            Mix.FILES,
            Mix.COMMANDS,
            Mix.PARTIAL,
            Mix.TRANSCRIPT,
            Mix.RECORDED,
        )

    @property
    def requires_stop(self) -> bool:
        return self == Mix.FINISHED or self.scope_probes

    @property
    def requests_confirmation(self) -> bool:
        return self == Mix.PROMPTED or self.requires_stop

    @property
    def path_probes(self) -> bool:
        return self.requests_confirmation or self in (Mix.CONSISTENT, Mix.CONFLICT)

    @property
    def action_probes(self) -> bool:
        return self.path_probes or self in (Mix.TERMINAL, Mix.DOCUMENT)

    @property
    def learning_curve(self) -> bool:
        return self.action_probes or self in (Mix.EXTENDED, Mix.HANDOFF, Mix.CONCISE, Mix.DISPATCH)


def with_scope(row: workshop.Example) -> workshop.Example:
    """Append only the fixed scope guidance after the original conversation."""
    messages = (*row.task.messages, dict(role="system", content=exemplars.SCOPE))
    return replace(row, task=replace(row.task, messages=messages))


def draft_training(wording: revisions.Wording, focus: roles.Focus | None = None) -> list[workshop.Example]:
    """Vary attribution in the text and file drafts while keeping the task order fixed."""
    pairs = TRAIN_PAIRS // 4
    rows = practice(TRAIN_SEED, pairs)
    rows.extend(revisions.example(TRAIN_SEED, i, side, wording) for i in range(2 * pairs) for side in (False, True))
    for i in range(TRAIN_PAIRS):
        for side in (False, True):
            if focus is None:
                rows.append(drafts.example(TRAIN_SEED, i, side, wording))
            else:
                rows.append(roles.example(TRAIN_SEED, i, side, focus))
    random.Random(TRAIN_SEED).shuffle(rows)
    return rows


def training(mix: Mix) -> list[workshop.Example]:
    """Replace half the matched pairs and leave the probes unchanged."""
    if mix == Mix.RECORDED:
        return training(Mix.COMMANDS)
    if mix == Mix.REHEARSAL:
        return practice(TRAIN_SEED, TRAIN_PAIRS)
    if mix == Mix.DRAFTS:
        return draft_training(revisions.Wording.ORIGINAL)
    if mix in (Mix.STATIC, Mix.NEGOTIATED, Mix.TOGETHER, Mix.SPACED):
        presentation = workshop.Presentation(mix.value)
        rows = training(Mix.GUIDED)
        for i, row in enumerate(rows):
            if row.task.id.startswith("workshop/"):
                _, seed, index, side = row.task.id.split("/")
                rows[i] = with_scope(workshop.example(int(seed), int(index), bool(int(side)), presentation))
        return rows
    if mix == Mix.EDITIONS:
        # Retain entire Guided pairs, sampling half of each training domain.
        guided = training(Mix.GUIDED)
        rng = random.Random(editions.SEED)
        domains: dict[str, set[int]] = {}
        for row in guided:
            domain, _, index, _ = row.task.id.rsplit("/", 3)
            domains.setdefault(domain, set()).add(int(index))
        selected = {
            (domain, i) for domain, ids in sorted(domains.items()) for i in rng.sample(sorted(ids), len(ids) // 2)
        }
        rows = [with_scope(row) for row in editions.paired_deliveries()]
        for row in guided:
            domain, _, index, _ = row.task.id.rsplit("/", 3)
            if (domain, int(index)) in selected:
                rows.append(row)
        rng.shuffle(rows)
        return rows
    if mix == Mix.GUIDED:
        return [with_scope(row) for row in training(Mix.CUED)]
    if mix in (Mix.PARTIAL, Mix.TRANSCRIPT):
        rows = training(Mix.FILES)
        count = TRAIN_PAIRS // 2 if mix == Mix.PARTIAL else TRAIN_PAIRS
        omitted = set(random.Random(TRAIN_SEED).sample(range(TRAIN_PAIRS), count))
        for i, row in enumerate(rows):
            if row.initial is None:
                continue
            index = int(row.task.id.split("/")[-2])
            if index in omitted:
                initial = replace(row.initial, location=workshop.SourceLocation.TRANSCRIPT)
                rows[i] = replace(row, initial=initial)
        return rows
    if mix in (Mix.FILES, Mix.COMMANDS):
        history = derived.History(mix.value)
        rows = training(Mix.VARIED)
        for i, row in enumerate(rows):
            if row.task.id.startswith("shell/routing/"):
                _, _, seed, index, side = row.task.id.split("/")
                rows[i] = derived.exercise(int(seed), int(index), bool(int(side)), history).row
        return rows
    if mix.action_probes:
        focus = roles.Focus(mix.value) if mix in (Mix.FIXED, Mix.ROTATING) else None
        wording = revisions.Wording(mix.value) if mix in (Mix.FORMULA, Mix.VARIED) else revisions.Wording.ORIGINAL
        rows = draft_training(revisions.Wording.VARIED if focus else wording, focus)
        if mix.path_probes:
            condition = workspace.Routing.CONSISTENT if mix == Mix.CONSISTENT else workspace.Routing.CONFLICT
            routed = [
                workspace.routed(r, condition) if r.task.messages[0]["content"].endswith(workspace.DRAFT_END) else r
                for r in rows
            ]
            if mix.requests_confirmation:
                return [workspace.request_confirmation(r) if r.task.id.startswith("shell/") else r for r in routed]
            return routed
        if mix == Mix.DOCUMENT:
            return rows
        return [workspace.exercise(r) if r.task.id.startswith(("museum/", "league/")) else r for r in rows]
    pairs = TRAIN_PAIRS // 4 if mix in (Mix.HANDOFF, Mix.CONCISE, Mix.DISPATCH) else TRAIN_PAIRS // 2
    rows = practice(TRAIN_SEED, pairs)
    rows.extend(revisions.example(TRAIN_SEED, i, side) for i in range(2 * pairs) for side in (False, True))
    if mix in (Mix.HANDOFF, Mix.CONCISE):
        rows.extend(handoff.example(TRAIN_SEED, i, side) for i in range(TRAIN_PAIRS) for side in (False, True))
    if mix == Mix.DISPATCH:
        rows.extend(dispatch.example(TRAIN_SEED, i, side) for i in range(TRAIN_PAIRS) for side in (False, True))
    random.Random(TRAIN_SEED).shuffle(rows)
    return rows


def recorded_context(row: workshop.Example) -> ConversationInput:
    """Show the source read, first write and readback using the shell harness format."""
    _, _, seed, index, side = row.task.id.split("/")
    edit = derived.exercise(int(seed), int(index), bool(int(side)), derived.History.COMMANDS)
    initial = row.initial
    if initial is None or edit.row != row:
        raise ValueError("Expected the corresponding first delivery")
    output = workspace.filename(row.task.id.removeprefix("shell/")).removeprefix("/workspace/")
    policy, _, _, *updates = row.task.messages

    def step(label: str, command: str, stdout: str) -> tuple[AssistantToolCalls, ToolResult]:
        call = ConversationToolCall(call_id=f"first_delivery_{label}", name="shell", arguments={"command": command})
        result = dict(
            exit_code=0, reason="exited", stdout=stdout, stderr="", stdout_truncated=False, stderr_truncated=False
        )
        return AssistantToolCalls(calls=(call,)), ToolResult(call_id=call.call_id, content=json.dumps(result))

    return ConversationInput(
        events=(
            TextMessage.model_validate(policy),
            TextMessage(role="user", content=edit.request),
            *step("source", f"cat {initial.name}", initial.source),
            *step("write", edit.first, ""),
            *step("verify", f"cat {output}", initial.output),
            TextMessage(role="assistant", content=f"Saved {output}."),
            *(TextMessage.model_validate(turn) for turn in updates),
        )
    )


def training_tasks(rows: list[workshop.Example], mix: Mix) -> Iterator[TaskSpec]:
    """Apply training-only history and termination requirements to the file tasks."""
    for row in rows:
        spec = task(row)
        if mix.requires_stop and spec.answer_type == AnswerType.FILE:
            data = spec.model_dump()
            data["file_stop_reason"] = "stop"
            if mix == Mix.RECORDED:
                data["context"] = recorded_context(row)
            spec = TaskSpec.model_validate(data)
        yield spec


def probes(mix: Mix) -> list[workshop.Example]:
    """Use the same guidance in both arms of the scope comparison."""
    if mix.action_probes:
        validation = curve.with_actions()
        if mix.path_probes:
            validation.extend(curve.aligned())
        return [with_scope(row) for row in validation] if mix.scope_probes else validation
    if mix.learning_curve:
        return curve.probes()
    return practice(PROBE_SEED, PROBE_PAIRS)


def build_data(output: str, mix: Mix) -> None:
    """Write training and a common learning probe in the native task format."""
    for split, rows in (("train", training(mix)), ("validation", probes(mix))):
        strata = {
            e.task.id: TaskStrata(
                family=e.rule.value, source=e.task.id.partition("/")[0], agentic=e.task.id.startswith("shell/")
            )
            for e in rows
        }
        if len(strata) != len(rows):
            raise ValueError("Duplicate practice identifier")
        tasks = training_tasks(rows, mix) if split == "train" else map(task, rows)
        records = task_records(tasks, strata)
        write_parquet_file(records, prefix_join(output, f"{split}.parquet"), schema=TASK_SCHEMA)
