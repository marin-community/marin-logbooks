# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Review the same source questions independently of models and reference labels."""

import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import click

from experiments.post_training.capabilities172 import blind_numbers, gsm_transfer, progress
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

SOLUTIONS = {
    "first": "a10e2066c7ee1a9b3df7647e98c5c0ed99f9625318e5c40143ab2cb2e9ddb8ec",
    "second": "a932e3038745e24d6503e980aa9648605c731ccd0e6047e61811c843d45fba0e",
}


QUESTION_SHA = {
    "first": "b387f7d8e18775b1edda50ca53f34e54f9ac52f8a497aa160c42035852a44f94",
    "second": "1a679337b8edf022c1a09aeaae42167c462f5941719ff89302450ca0e8871258",
}


def solver_keys(root: Path, cases: list[gsm_transfer.GsmCase], name: str) -> dict:
    """Match each judgment to the exact released question presented to its solver."""
    manifest = blind_numbers.question_order(cases, name)
    rendered = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in manifest)
    if hashlib.sha256(rendered.encode()).hexdigest() != QUESTION_SHA[name]:
        raise ValueError("Review questions differ from the original blinded submission")
    blob = (root / name / "solved.jsonl").read_bytes()
    if hashlib.sha256(blob).hexdigest() != SOLUTIONS[name]:
        raise ValueError(f"Changed review for {name}")
    rows = [json.loads(line) for line in blob.splitlines()]
    if [r["id"] for r in rows] != [item["id"] for item in manifest]:
        raise ValueError("Review IDs differ from the prompt order")
    for r in rows:
        if (
            r["quality"] not in {"clear", "ambiguous", "broken"}
            or not r["check"]
            or not Decimal(r["answer"]).is_finite()
        ):
            raise ValueError(f"Invalid judgment {r['id']}")
    return {r["id"]: r for r in rows}


def classification(reference: str, first: dict, second: dict) -> str:
    """Retain only clear prompts with three identical numerical answers for a sensitivity check."""
    if first["quality"] != "clear" or second["quality"] != "clear":
        return "uncertain_question"
    x, y = Decimal(first["answer"]), Decimal(second["answer"])
    if x != y:
        return "solvers_disagree"
    if x != Decimal(reference.replace(",", "").replace("\u2212", "-")):
        return "solvers_differ_from_key"
    return "unanimous"


def restricted_panel(
    cases: list[gsm_transfer.GsmCase], keep: set[str], spec: tuple[str, str, str]
) -> dict[str, list[progress.Outcome]]:
    """Score the full input files before conditioning on the independent review."""
    endpoint, receipt, folder = spec
    model = evaluation.model(None if receipt == "release" else Path(receipt))
    panel = evaluation.gsm_panel(cases)
    raw = client.load_rows(Path(folder) / "gsm.jsonl", panel.tasks, model, panel.budget, endpoint)
    if len(raw) != len(panel.tasks):
        raise ValueError("Expected the complete word problem panel")
    groups, _ = report.score_gsm(raw, cases)
    bare = progress.by_case(groups["single_number"])
    for c in cases:
        k = c.case_id + "/single_number"
        r = raw[k]
        clean = blind_numbers.bare_match(c, r["answer"], r["finish_reason"])
        if clean != bare[c.case_id].correct:
            raise ValueError(f"Single-number extraction discrepancy for {k}")
    return {name: [outcome for outcome in group if outcome.case_id in keep] for name, group in groups.items()}


@click.command()
@click.argument("root", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--gsm", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--left", type=(str, str, str), required=True, metavar="ENDPOINT RECEIPT DIRECTORY")
@click.option("--right", type=(str, str, str), required=True, metavar="ENDPOINT RECEIPT DIRECTORY")
def main(root: Path, gsm: Path, left: tuple[str, str, str], right: tuple[str, str, str]) -> None:
    """Measure sensitivity to retaining only clear questions with unanimous quantities."""
    cases = evaluation.gsm_cases(gsm)
    first, second = (solver_keys(root, cases, name) for name in SOLUTIONS)
    decision = {}
    for c in cases:
        identity = blind_numbers.digest("question-172/" + c.case_id)[:16]
        decision[c.case_id] = classification(c.expected, first[identity], second[identity])
    keep = {k for k, d in decision.items() if d == "unanimous"}
    groups = [restricted_panel(cases, keep, spec) for spec in (left, right)]
    comparison = progress.compare(*groups)
    click.echo(json.dumps(dict(source=Counter(decision.values()), change=comparison), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
