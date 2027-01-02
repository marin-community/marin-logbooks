# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Materialize ARC grids whose targets are identified by a checked transformation."""

import json
from collections.abc import Iterator
from itertools import product

from p1_arc import grid_key
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    JsonValueAnswer,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource
from taskforge.model.controls import Candidate, Control, ControlKind, RewardBand
from taskforge.stages.quality import CANONICAL_REPLY
from verifyit.spec import NumericTypePolicy, StructuredExactSpec

Grid = tuple[tuple[int, ...], ...]


def transform(grid: Grid, rotation: int, flip: bool, background: int | None) -> Grid:
    """Apply a cropped or full-frame dihedral transform."""
    if background is not None:
        cells = [(r, c) for r, row in enumerate(grid) for c, value in enumerate(row) if value != background]
        if not cells:
            return ()
        top, bottom = min(r for r, _ in cells), max(r for r, _ in cells)
        left, right = min(c for _, c in cells), max(c for _, c in cells)
        grid = tuple(row[left : right + 1] for row in grid[top : bottom + 1])
    if flip:
        grid = tuple(row[::-1] for row in grid)
    for _ in range(rotation):
        grid = tuple(zip(*grid[::-1], strict=True))
    return grid


def fit_palette(grids: list[tuple[Grid, Grid]]) -> dict[int, int] | None:
    """Infer a single color mapping consistent across every aligned training cell."""
    palette = {}
    for before, after in grids:
        if len(before) != len(after) or not before or len(before[0]) != len(after[0]):
            return None
        for incoming, outgoing in zip(before, after, strict=True):
            for old, new in zip(incoming, outgoing, strict=True):
                if palette.setdefault(old, new) != new:
                    return None
    return palette


def predictions(examples: list[tuple[Grid, Grid]], test: Grid) -> Iterator[tuple[Grid | None, str]]:
    """Enumerate registered transform witnesses without reading the test answer."""
    for turns, mirror, background in product(range(4), (False, True), (None, *range(10))):
        aligned = [(transform(before, turns, mirror, background), after) for before, after in examples]
        palette = fit_palette(aligned)
        if palette is None:
            continue
        transformed = transform(test, turns, mirror, background)
        witness = f"quarter_turns={turns}, reflected={mirror}, crop_background={background}, palette={palette}"
        if not transformed or any(color not in palette for row in transformed for color in row):
            yield None, witness
        else:
            yield tuple(tuple(palette[color] for color in row) for row in transformed), witness


def verified_grid_task(identity: str, source: dict) -> tuple[TaskSpec, tuple[Control, ...]] | None:
    """Require all fitted witnesses to agree and match the qualified target."""
    examples = [(grid_key(pair["input"]), grid_key(pair["output"])) for pair in source["train"]]
    if len({before for before, _ in examples}) < 2:
        return None
    test = grid_key(source["test"])
    answer = grid_key(source["answer"])
    if any(before == test for before, _ in examples):
        return None
    fitted = list(predictions(examples, test))
    if {value for value, _ in fitted} != {answer}:
        return None
    pairs = "\n\n".join(
        f"Input: {json.dumps(pair['input'])}\nOutput: {json.dumps(pair['output'])}"
        for pair in source["train"]
    )
    prompt = (
        "Infer the transformation from the completed input and output pairs. "
        "Apply it to the last input. Give only the output JSON grid.\n\n"
        f"{pairs}\n\nLast input: {json.dumps(source['test'])}"
    )
    expected = json.dumps(source["answer"])
    wrong = [list(row) for row in answer]
    wrong[0][0] = (wrong[0][0] + 1) % 10
    shape = [*source["answer"], list(answer[0])]
    task = TaskSpec(
        id=f"arc-{identity}",
        source=Source(
            dataset="taskforge-188/arc-qualified",
            revision=source["source_revision"],
            row=source["seed_id"],
            importer_revision="exact-grid-witness-v2",
        ),
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.JSON,
        answer_format=JsonValueAnswer(),
        grader=verifyit_package(StructuredExactSpec(source["answer"], numeric_types=NumericTypePolicy.STRICT)).grader,
        resources=ResourceGroups(
            oracle=(
                inline_resource(CANONICAL_REPLY, expected.encode()),
                inline_resource("solution/grid-rule.txt", fitted[0][1].encode()),
            )
        ),
        labels={"capability_category": source["rule_class"]},
    )
    failures = (json.dumps(wrong), json.dumps(shape))
    controls = (
        Control(Candidate(expected), RewardBand(Outcome.GRADED, reward_min=1), ControlKind.POSITIVE),
        *(
            Control(Candidate(reply), RewardBand(Outcome.GRADED, reward_max=0), ControlKind.NEGATIVE)
            for reply in failures
        ),
        Control(Candidate("["), RewardBand(Outcome.SUBMISSION_FAILURE), ControlKind.NEGATIVE),
    )
    return task, controls
