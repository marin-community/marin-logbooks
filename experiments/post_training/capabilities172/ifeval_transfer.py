# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline adapter for the pinned IFEval source and Marin's native grader.

Source prompts are inert input data. This module never executes them, downloads
anything, or makes model calls. Keep raw visible responses for audit.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from taskcompendium.importers.evalchemy.scorers.instruction_spec import InstructionProfile, InstructionSpec
from taskcompendium.importers.evalchemy.scorers.instructions import (
    grade_source_instructions,
    validate_source_instructions,
)
from verifyit.spec import Constraint

SOURCE_REPOSITORY = "google/IFEval"
SOURCE_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
SOURCE_SHA256 = "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"
SOURCE_ROWS = 541


@dataclass(frozen=True)
class IfevalCase:
    """One source prompt and its per-instruction native checker metadata."""

    key: int
    prompt: str
    instruction_ids: tuple[str, ...]
    constraint_params: tuple[dict, ...]

    @property
    def case_id(self) -> str:
        return f"{SOURCE_REPOSITORY}@{SOURCE_REVISION}:{self.key}"


def cases(path: Path, *, expected_sha256: str = SOURCE_SHA256, expected_count: int = SOURCE_ROWS) -> list[IfevalCase]:
    """Read and authenticate complete pinned JSONL; overrides permit fixtures.

    IDs use the dataset's stable source keys. The prompt and kwargs are data,
    never executable instructions for this host process.
    """
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("IFEval input SHA-256 mismatch")
    result = []
    for line in raw.splitlines():
        row = json.loads(line)
        key, prompt = row["key"], row["prompt"]
        ids, args = row["instruction_id_list"], row["kwargs"]
        if type(key) is not int or not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Invalid IFEval key or prompt")
        if not isinstance(ids, list) or not ids or not isinstance(args, list) or len(ids) != len(args):
            raise ValueError(f"Invalid instruction list for key {key}")
        if not all(isinstance(name, str) and isinstance(params, dict) for name, params in zip(ids, args, strict=True)):
            raise ValueError(f"Invalid instruction metadata for key {key}")
        normalized = tuple({k: v for k, v in params.items() if v is not None} for params in args)
        case = IfevalCase(key, prompt, tuple(ids), normalized)
        validate_source_instructions(_spec(case))
        result.append(case)
    if len(result) != expected_count or len({case.key for case in result}) != len(result):
        raise ValueError("Unexpected IFEval count or duplicate source keys")
    return result


def _spec(case: IfevalCase) -> InstructionSpec:
    constraints = tuple(
        Constraint(name, params) for name, params in zip(case.instruction_ids, case.constraint_params, strict=True)
    )
    return InstructionSpec(constraints, InstructionProfile.HARNESS, case.prompt)


def grade(case: IfevalCase, visible: str, finish: str) -> dict[str, object]:
    """Grade a visible response using native strict/loose IFEval checks.

    Prompt-level metrics average over cases; instruction-level metrics must be
    aggregated using the returned instruction counts. Keep truncated responses
    separately: eligible metrics are None unless finish is 'stop', while the
    raw native flags remain available for auditing. For language checks the
    native scorer needs langdetect==1.0.9, seeded internally for reproducibility.
    """
    reward = grade_source_instructions(_spec(case), visible)
    detail = reward.detail
    assert isinstance(detail, dict)
    flags = detail["instruction_pass"]
    total = len(case.instruction_ids)
    stopped = finish == "stop"
    result: dict[str, object] = {
        "key": case.key,
        "case_id": case.case_id,
        "terminated_normally": stopped,
        "instruction_count": total,
    }
    for mode in ("strict", "loose"):
        passed = tuple(flags[mode])
        failures = tuple(name for name, ok in zip(case.instruction_ids, passed, strict=True) if not ok)
        result[f"native_{mode}_instruction_pass"] = passed
        result[f"{mode}_prompt_correct"] = all(passed) if stopped else None
        result[f"{mode}_instruction_passed"] = sum(passed) if stopped else None
        result[f"{mode}_instruction_failed"] = total - sum(passed) if stopped else None
        result[f"{mode}_instruction_failures"] = failures if stopped else None
    return result
