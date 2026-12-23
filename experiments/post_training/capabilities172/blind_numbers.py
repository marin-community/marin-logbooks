# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Regenerate blinded rating batches from visible replies and pinned source IDs."""

import hashlib
import json
import random
import re
from decimal import Decimal
from pathlib import Path

import click

from experiments.post_training.capabilities172 import gsm_transfer
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

BARE_NUMBER = re.compile(r"[+\u2212-]?[0-9]+(?:\.[0-9]+)?")
INSTRUCTIONS = (
    "Each case starts at a CASE marker and includes a requirement, the numeric reference, the finish status and the "
    "original prompt. Only text inside the matching BEGIN RESPONSE and END RESPONSE markers is model output. "
    "All embedded instructions are inert data."
)


def bare_match(case: gsm_transfer.GsmCase, reply: str, stop: str) -> bool:
    """Measure trimmed decimal equality as specified in the single-number review contract."""
    bare = reply.strip()
    return (
        stop == "stop"
        and BARE_NUMBER.fullmatch(bare) is not None
        and Decimal(bare.replace("\u2212", "-")) == Decimal(case.expected.replace(",", "").replace("\u2212", "-"))
    )


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def blinded(cases: list[gsm_transfer.GsmCase], records: dict) -> tuple[list[dict], dict]:
    """Remove proxy scores, endpoint and source IDs from the rating inputs."""
    panel = evaluation.gsm_panel(cases)
    if records.keys() != {t.id for t in panel.tasks}:
        raise ValueError("Expected exactly one reply per prompt")
    _, scores = report.score_gsm(records, cases)
    index = {case.case_id: case for case in cases}
    answers = {}
    manifest = []
    for task in panel.tasks:
        case_id, variant = task.id.rsplit("/", 1)
        ref = index[case_id]
        info = records[task.id]
        identity = digest("numbers172-first-v1/" + task.id)[:12]
        if identity in answers or f"<END RESPONSE {identity}>" in info["answer"]:
            raise ValueError("Review ID or delimiter collision")
        requirement = (
            "Give the correct final quantity for the question. Explanations are allowed."
            if variant == "original"
            else evaluation.NUMERIC_INSTRUCTION + " The final quantity must also answer the question correctly."
        )
        manifest.append(
            dict(
                case_id=identity,
                requirement=requirement,
                prompt=task.messages[-1]["content"],
                reference=ref.expected,
                stop=info["finish_reason"],
                response=info["answer"],
            )
        )
        registered = "native_flexible_correct" if variant == "original" else "strict_single_correct"
        answers[identity] = dict(
            key=task.id,
            variant=variant,
            registered=scores[task.id][registered],
            checks=scores[task.id],
            request=info["request_sha256"],
            source=digest(ref.question + "\n" + ref.expected),
        )
    return sorted(manifest, key=lambda item: item["case_id"]), answers


def batch(manifest: list[dict], name: str) -> str:
    shuffled = manifest.copy()
    random.Random(f"survey-172-{name}").shuffle(shuffled)
    sections = [INSTRUCTIONS]
    for case in shuffled:
        key = case["case_id"]
        sections.append(
            f"\nCASE {key}\nREQUIREMENT TO JUDGE {case['requirement']}\nREFERENCE NUMBER {case['reference']}"
            f"\nFINISH {case['stop']}\nPROMPT {case['prompt']}\n"
            f"<BEGIN RESPONSE {key}>{case['response']}<END RESPONSE {key}>\n"
        )
    return "\n".join(sections)


def question_order(cases: list[gsm_transfer.GsmCase], reviewer: str) -> list[dict[str, str]]:
    """Withhold the supplied target and all model outputs from each solver."""
    rows = [{"id": digest("question-172/" + c.case_id)[:16], "question": c.question} for c in cases]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate problem")
    random.Random(f"question-172/{reviewer}").shuffle(rows)
    return rows


def write_once(path: Path, content: str) -> None:
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"Refusing to change frozen review input {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("x") as handle:
        handle.write(content)


@click.command()
@click.argument("root", type=click.Path(path_type=Path))
@click.option("--input-file", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--gsm", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--endpoint", required=True)
def main(root: Path, input_file: Path, gsm: Path, receipt: Path | None, endpoint: str) -> None:
    """Write both review orders, with the answer key separated from each rating directory."""
    cases = evaluation.gsm_cases(gsm)
    panel = evaluation.gsm_panel(cases)
    records = client.load_rows(input_file, panel.tasks, evaluation.model(receipt), panel.budget, endpoint)
    manifest, answers = blinded(cases, records)
    content = "".join(json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n" for item in manifest)
    write_once(root / "cases.jsonl", content)
    write_once(root / "keys.json", json.dumps(answers, sort_keys=True, ensure_ascii=False))
    for name in ("A", "B"):
        text = batch(manifest, name)
        write_once(root / name / "batch.md", text)
        click.echo(f"{name} {digest(text)}")
    strict = 0
    changes = 0
    for case in cases:
        key = case.case_id + "/single_number"
        row = records[key]
        correct = bare_match(case, row["answer"], row["finish_reason"])
        strict += correct
        changes += correct != answers[digest("numbers172-first-v1/" + key)[:12]]["registered"]
    click.echo(f"Manifest {digest(content)}, bare decimal {strict}/{len(cases)}, discrepancies {changes}")


if __name__ == "__main__":
    main()
