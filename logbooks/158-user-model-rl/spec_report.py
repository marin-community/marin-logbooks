# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Report original grades and a separate name-only counterfactual on private spec_interaction outputs."""

import argparse
import ast
import asyncio
import json
import re
from pathlib import Path

from artifact_grades import ace_grade
from fidelity_eval import load_pilot_examples
from spec_interaction import Arm
from taskcompendium.models import TaskSpec

BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)


def name_only_variant(answer: str, required: str) -> str | None:
    """Expose a single top-level function under the public API name without editing its behavior."""
    blocks = list(BLOCK.finditer(answer))
    start, end = blocks[-1].span(1) if blocks else (0, len(answer))
    code = answer[start:end]
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    functions = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(functions) != 1 or required in functions or not required.isidentifier():
        return None
    return answer[:end] + f"\n{required} = {functions[0]}\n" + answer[end:]


async def summarize(rows: list[dict], tasks: dict[str, TaskSpec]) -> None:
    for arm in Arm:
        group = [r for r in rows if r["arm"] == arm]
        if not group:
            continue
        if len({r["task_id"] for r in group}) != len(group):
            raise ValueError("Repeated task in arm")
        branches = [r["live"] for r in group]
        paired = any("generic" in r for r in group) and all(
            "generic" in r or not r["live"]["grades"] or r["live"]["grades"][0] for r in group
        )
        controls = [r["generic"] if "generic" in r else r["live"] for r in group]
        print(
            arm,
            len(group),
            "asked",
            sum(bool(d["questions"]) for d in branches),
            "max user turns",
            max(len(d["exchanges"]) + 1 for d in branches),
        )
        for label, ds in (("live", branches), ("generic", controls)):
            if label == "generic" and not paired:
                continue
            print(label, [sum(any(d["grades"][:i]) for d in ds) for i in range(1, 7)])
        if arm != Arm.INTERACTIVE:
            continue
        count: int = 0
        rescued: int = 0
        missing: int = 0
        unspoken: int = 0
        feedback = [message for d in branches for message in d["feedback"]]
        print("example wording", sum("oh can you" in text.lower() for text in feedback), len(feedback))
        for row in group:
            d = row["live"]
            if d["stop"] not in ("", "no_actionable_feedback") or any(d["grades"]):
                continue
            name = re.search(r"function (?:called |named )?`(\w+)`", row["source"])
            if not name:
                raise ValueError("Missing public function name")
            required = name[1]
            response = d["messages"][-1]["content"]
            if not re.search(r"\bdef\s+" + re.escape(required) + r"\s*\(", response):
                missing += 1
                unspoken += int(
                    required not in d["messages"][1]["content"] and all(required not in s for _, s in d["exchanges"])
                )
            variant = name_only_variant(response, required)
            if variant is None:
                continue
            count += 1
            score = await ace_grade(tasks[row["task_id"]], variant)
            rescued += int(score.passed)
            print(required, "passed after binding" if score.passed else "still failed")
        print("missing def", missing, "unspoken", unspoken, "eligible", count, "recovered", rescued)


async def run(pilot: Path, paths: list[Path]) -> None:
    tasks = {ex.full_spec.id: ex.full_spec for ex in load_pilot_examples(pilot, families=("code_python",))}
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        print(path.name)
        await summarize([r for r in rows if r["task_id"] in tasks], tasks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    asyncio.run(run(args.pilot_dir, args.paths))
