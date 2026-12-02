# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit the completed three-seed native baseline against its frozen case bank."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq
from skyrl_gym.closure_task import SNOWBALL_TURN_END_MARKERS
from verifyit.closure_scoring import (
    CLOSURE_REGION_SCORER,
    ClosureFormat,
    ContinuationOutcome,
    closure_response_content,
    continuation_outcome,
    score_closure_region,
)

SEEDS = (42, 43, 44)
ATTEMPT = "a6bcd04e677a"
SOURCE = "ec1f1d94a271795ee0cb4051f615c162d4b3768c"
VALIDATION_SHA256 = "5264e80279aa689ed94d5c6b77ad2cedf2b7300cb229a1e342ed4a6081573142"
BASELINE_ROOT = (
    "s3://marin-us-east-08a/marin/users/benfeuer/checkpoints/mochi-structure-closure/"
    "closure-baseline-9afb10a651-in-fac81a19/2026.12.02.1"
)
RENDERED_ROOT = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-structure-closure/data/2026.12.01.v1"


@dataclass(frozen=True)
class Case:
    source_task_id: str
    family: str
    control: str
    prompt_token_ids: tuple[int, ...]
    prefix: str
    expected: str
    format: ClosureFormat


def file_identity(path: Path) -> dict:
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def frozen_cases(path: Path) -> dict[str, Case]:
    if file_identity(path)["sha256"] != VALIDATION_SHA256:
        raise ValueError("The validation bank differs from the published rendered file")
    cases = {}
    for row in pq.read_table(path).to_pylist():
        lowered = json.loads(row["task_rollout_spec"])
        task = lowered["task"]
        prompt = task["grader"]["contract"]["extras"]
        task_id = task["id"]
        if task_id in cases or row["split"] != "validation" or lowered["harness"] != "structure_closure":
            raise ValueError("Frozen validation identity is inconsistent")
        if (row["family"], row["control"]) != (prompt["family"], prompt["control"]):
            raise ValueError("Frozen case strata differ from the verifier contract")
        tokens = tuple(prompt["prompt_token_ids"])
        digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        if digest != row["prompt_token_sha256"]:
            raise ValueError("Frozen case prompt hash is inconsistent")
        cases[task_id] = Case(
            row["source_task_id"],
            row["family"],
            row["control"],
            tokens,
            prompt["prefix"],
            prompt["expected"],
            ClosureFormat(prompt["format"]),
        )
    if len(cases) != 14784 or len({case.source_task_id for case in cases.values()}) != 704:
        raise ValueError("Frozen validation case/source coverage changed")
    return cases


def audit_seed(path: Path, cases: dict[str, Case]) -> dict:
    seen = set()
    family_counts = defaultdict(Counter)
    control_counts = defaultdict(Counter)
    stops = Counter()
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            task_id = row["task_id"]
            if task_id not in cases or task_id in seen or row["attempt_id"] != ATTEMPT:
                raise ValueError("Baseline contains an unknown/duplicate task or another attempt")
            seen.add(task_id)
            case = cases[task_id]
            if tuple(row["prompt_token_ids"]) != case.prompt_token_ids:
                raise ValueError(f"Baseline prompt tokens changed: {task_id}")
            verification = row["verification"]
            if not verification or verification["status"] != "verified" or row["exception_type"] is not None:
                raise ValueError(f"This completed baseline has an unscored case: {task_id}")
            content = closure_response_content(
                row["output_response"], stop_reason=row["stop_reason"], terminal_markers=SNOWBALL_TURN_END_MARKERS
            )
            completed = case.prefix + content
            score = score_closure_region(completed, case.expected, case.format)
            metrics = {name: int(value) for name, value in asdict(score).items()}
            prefix = f"{CLOSURE_REGION_SCORER}/{case.family}/{case.control}/"
            if any(row["env_metrics"][prefix + name] != value for name, value in metrics.items()):
                raise ValueError(f"Recomputed score differs from the actual native grader: {task_id}")
            if float(verification["score"]) != float(score.success):
                raise ValueError(f"Native verifier score differs from recomputation: {task_id}")
            metrics["rows"] = 1
            metrics["syntax_failures"] = int(not score.syntax_complete)
            metrics["early_reference_closure"] = int(
                continuation_outcome(completed, case.expected, case.format)
                == ContinuationOutcome.REFERENCE_PREFIX_CLOSED_EARLY
            )
            family_counts[case.family].update(metrics)
            control_counts[f"{case.family}/{case.control}"].update(metrics)
            stops[row["stop_reason"]] += 1
    if seen != cases.keys():
        raise ValueError(f"Baseline omitted {len(cases.keys() - seen)} frozen cases")
    return {
        "file": file_identity(path),
        "rows": len(seen),
        "verified": len(seen),
        "task_ids_sha256": hashlib.sha256("\n".join(sorted(seen)).encode()).hexdigest(),
        "families": {key: dict(value) for key, value in sorted(family_counts.items())},
        "controls": {key: dict(value) for key, value in sorted(control_counts.items())},
        "stop_reasons": dict(stops),
        "prompt_token_mismatches": 0,
        "native_score_mismatches": 0,
    }


def report(directory: Path) -> dict:
    cases = frozen_cases(directory / "validation.parquet")
    reports = {str(seed): audit_seed(directory / f"seed{seed}.jsonl", cases) for seed in SEEDS}
    families = sorted({case.family for case in cases.values()})
    excluded = [
        family
        for family in families
        if all(reports[str(seed)]["families"][family]["syntax_failures"] == 0 for seed in SEEDS)
    ]
    return {
        "schema": 1,
        "source_commit": SOURCE,
        "attempt_id": ATTEMPT,
        "baseline_root": BASELINE_ROOT,
        "rendered_root": RENDERED_ROOT,
        "validation": file_identity(directory / "validation.parquet"),
        "validation_cases": len(cases),
        "source_tasks": len({case.source_task_id for case in cases.values()}),
        "seeds": reports,
        "excluded_syntax_families": excluded,
        "target_families": [family for family in families if family not in excluded],
        "selection_rule": (
            "Exclude syntax-repair families only if all three full baseline passes have zero syntax failures"
        ),
        "early_closure_definition": (
            "Exact strict reference prefix closed early; conservative diagnostic, not all semantic premature closure"
        ),
        "repeats_are_independent_tasks": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(report(args.directory), indent=2, sort_keys=True) + "\n")
