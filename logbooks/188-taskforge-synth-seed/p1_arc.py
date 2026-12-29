# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write ARC proposals from the audited, held-out screened seed manifest."""

import argparse
import json
from collections.abc import Iterator

from p1_seeds import REPAIR_OUTPUT, authoring_record, qualified_seed_rows
from p1_specialized import admit, render_proposals
from rigging.filesystem.storage_path import StoragePath

FAMILY = "arc-agi-2"
REASONING_RULES = frozenset(
    {
        "OBJECT_SELECTION_OR_RELATION",
        "COUNTING",
        "SYMMETRY_OR_COMPLETION",
        "PATTERN_EXTRAPOLATION",
        "CONTEXT_DEPENDENT",
        "LOCAL_CELL_RULE",
        "COMPOSITION",
    }
)
INSTRUCTIONS = (
    "Present the exact supplied training input/output pairs and test input as the few-shot puzzle. "
    "The solver returns only the predicted test output as a JSON grid. Keep the reference grid and rule private. "
    "Derive the rule from the supplied examples and check it against the test input. Discard the proposal if an "
    "incompatible rule explains the examples or the private target cannot be reproduced. Use VerifyIt structured "
    "exact equality against the full grid. A changed cell, a mismatched shape, and malformed JSON must score zero."
)


def grid_key(grid: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    if not isinstance(grid, list) or not 1 <= len(grid) <= 30 or not isinstance(grid[0], list):
        raise ValueError("Invalid ARC grid height")
    width = len(grid[0])
    if not 1 <= width <= 30 or any(
        not isinstance(row, list)
        or len(row) != width
        or any(type(cell) is not int or not 0 <= cell <= 9 for cell in row)
        for row in grid
    ):
        raise ValueError("Invalid ARC grid shape or palette")
    return tuple(tuple(row) for row in grid)


def records(rows: list[dict]) -> Iterator[dict]:
    for row in rows:
        puzzle = json.loads(row["text"])
        examples = puzzle["train"]
        test = puzzle["test"]
        answer = puzzle["answer"]
        rule = row["rule"]
        if rule not in REASONING_RULES:
            raise ValueError("ARC seed lacks a verified reasoning rule class")
        inputs = {grid_key(example["input"]) for example in examples}
        if not inputs or len(inputs) != len(examples) or grid_key(test) in inputs:
            raise ValueError("ARC training and test inputs must differ")
        for example in examples:
            grid_key(example["output"])
        grid_key(answer)
        yield {**authoring_record(row), "train": examples, "test": test, "answer": answer, "rule_class": rule}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-manifest", type=StoragePath, required=True)
    parser.add_argument("--output", type=StoragePath, default=REPAIR_OUTPUT)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    rows = qualified_seed_rows(args.seed_manifest, FAMILY)
    writer = render_proposals if args.render_only else admit
    writer(FAMILY, records(rows), INSTRUCTIONS, output=args.output)


if __name__ == "__main__":
    main()
