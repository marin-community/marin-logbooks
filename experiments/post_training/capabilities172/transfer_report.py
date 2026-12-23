# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score first visible answers after binding the entire transfer panel to the run."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import gsm_transfer, ifeval_transfer, progress, reviewer, stretch, study
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.hierarchy163 import edit_study

type Suite = dict[str, list[progress.Outcome]]


def _outcome(row: dict, key: str, domain: str, correct: bool, distractor: bool = False) -> progress.Outcome:
    if any(v for name, v in row["flags"].items() if name.endswith("_exceeded")):
        raise ValueError(f"Budget exceeded: {key}")
    normal = row["finish_reason"] == "stop"
    return progress.Outcome(
        key,
        domain,
        normal and correct,
        normal and distractor,
        row["finish_reason"],
        row["usage"]["prompt_tokens"],
        row["usage"]["completion_tokens"],
    )


def score_review(rows: dict) -> Suite:
    variants = defaultdict(list)
    for case in reviewer.cases(evaluation.SEED):
        row = rows[f"{case.case_id}/{case.variant}"]
        value = row["answer"].strip()
        variants[case.variant].append(
            _outcome(row, case.case_id, case.domain, value == case.expected, value == case.distractor)
        )
    return variants


def score_gsm(rows: dict, cases: list[gsm_transfer.GsmCase]) -> tuple[Suite, dict]:
    variants = defaultdict(list)
    evidence = {}
    for case in cases:
        for variant in evaluation.WORD_PROBLEMS:
            key = f"{case.case_id}/{variant}"
            row = rows[key]
            measurement = gsm_transfer.grade(case, row["answer"], row["finish_reason"])
            evidence[key] = measurement
            score = measurement["native_flexible_correct" if variant == "original" else "strict_single_correct"]
            variants[variant].append(_outcome(row, case.case_id, "word_problem", bool(score)))
    return variants, evidence


def score_instructions(rows: dict, cases: list[ifeval_transfer.IfevalCase]) -> tuple[Suite, dict]:
    variants = defaultdict(list)
    evidence = {}
    for case in cases:
        row = rows[case.case_id]
        measurement = ifeval_transfer.grade(case, row["answer"], row["finish_reason"])
        evidence[case.case_id] = measurement
        for mode in ("strict", "loose"):
            variants[mode].append(
                _outcome(row, case.case_id, str(len(case.instruction_ids)), bool(measurement[mode + "_prompt_correct"]))
            )
    return variants, evidence


def score_long(rows: dict) -> Suite:
    variants = defaultdict(list)
    for case in stretch.cases("heldout"):
        for variant in evaluation.LONG_VARIANTS:
            row = rows[f"{case.case_id}/{variant}"]
            grade = study.grade(case, variant, row["answer"], row["finish_reason"])
            variants[variant].append(
                _outcome(row, case.case_id, f"{case.domain}/{case.level}", grade["correct"], grade["distractor"])
            )
    return variants


def score_edits(rows: dict, split: str) -> Suite:
    variants = defaultdict(list)
    for trial in edit_study.trials(split, ("plain",)):
        row = rows[f"{split}/{trial.key}"]
        grade = trial.score(row["answer"], row["finish_reason"])
        case = trial.case
        variants[case.variant].append(
            _outcome(row, case.case_id, case.domain, grade["correct"], grade.get("followed_distractor", False))
        )
    return variants


def scored(
    directory: Path, endpoint: str, receipt: Path | None, gsm: Path, ifeval: Path
) -> tuple[dict[str, Suite], dict]:
    """Reject any changed prompts, endpoints, model, budget or incomplete panel."""
    binding = evaluation.model(receipt)
    results = {}
    for panel in evaluation.panels(gsm, ifeval):
        rows = client.load_rows(directory / (panel.name + ".jsonl"), panel.tasks, binding, panel.budget, endpoint)
        if len(rows) != len(panel.tasks):
            raise ValueError(f"Incomplete {panel.name} panel")
        results[panel.name] = rows
    math, math_details = score_gsm(results["gsm"], evaluation.gsm_cases(gsm))
    instructions, instruction_details = score_instructions(results["ifeval"], evaluation.instruction_cases(ifeval))
    suites = {
        "review": score_review(results["review"]),
        "gsm": math,
        "ifeval": instructions,
        "long": score_long(results["long"]),
        "edits": score_edits(results["edits"], "heldout"),
        "program": score_edits(results["edits"], "program"),
    }
    return suites, {"gsm": math_details, "ifeval": instruction_details}


def secondary(detail: dict) -> dict:
    """Report extraction disagreements and micro-averaged constraint adherence."""
    gsm = defaultdict(Counter)
    for key, r in detail["gsm"].items():
        result = gsm[key.rsplit("/", 1)[-1]]
        result["n"] += 1
        result["numeric_coverage"] += r["flexible_correct"] is not None
        result["numeric_correct"] += bool(r["flexible_correct"])
        result["native_flexible"] += r["native_flexible_correct"]
        result["native_strict"] += r["native_strict_correct"]
        result["native_only"] += r["native_flexible_correct"] and not r["flexible_correct"]
        result["independent_only"] += bool(r["flexible_correct"]) and not r["native_flexible_correct"]
    instructions = Counter()
    for r in detail["ifeval"].values():
        instructions["n"] += r["instruction_count"]
        for mode in ("strict", "loose"):
            instructions[mode] += r[mode + "_instruction_passed"] or 0
    return {"gsm": dict(gsm), "instruction_totals": dict(instructions)}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--gsm", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--ifeval", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--reference", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--reference-endpoint")
@click.option("--reference-receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
def main(
    directory: Path,
    endpoint: str,
    receipt: Path | None,
    gsm: Path,
    ifeval: Path,
    reference: Path | None,
    reference_endpoint: str | None,
    reference_receipt: Path | None,
) -> None:
    """Emit summaries to stdout and retain extraction evidence beside the private results."""
    suites, detail = scored(directory, endpoint, receipt, gsm, ifeval)
    report = {"scores": {k: progress.describe(s) for k, s in suites.items()}, "checks": secondary(detail)}
    if reference is not None:
        if not reference_endpoint:
            raise click.UsageError("Reference endpoint required for a comparison")
        before, _ = scored(reference, reference_endpoint, reference_receipt, gsm, ifeval)
        report["change"] = {k: progress.compare(before[k], s) for k, s in suites.items()}
    (directory / "extraction.json").write_text(json.dumps(detail, sort_keys=True, allow_nan=False))
    click.echo(json.dumps(report, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
