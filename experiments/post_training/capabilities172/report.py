# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize complete matched capability panels without changing their scores."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import core_tasks, study
from experiments.post_training.hierarchy163 import edit_report, edit_study

PAIRS = (
    ("direct", "free"),
    ("free", "check"),
    ("direct", "structured"),
    ("direct", "revision"),
    ("neutral", "conflict"),
)
SCORES = (
    "correct",
    "compliant",
    "last_correct",
    "distractor",
    "last_distractor",
    "multiple_candidates",
    "no_candidate",
    "lenient_single",
)


def validated_rows(path: Path, model: str, split: str) -> tuple[list[edit_study.Trial], dict[str, dict]]:
    """Require one full panel with matching requests, scores, endpoint, and model."""
    if not path.is_file():
        raise ValueError(f"Missing result file: {path}")
    panel = study.panel(split)
    try:
        rows = edit_study.load_rows(path, panel, edit_study.MODELS[model])
    except KeyError as error:
        raise ValueError(f"Unexpected trial key or missing field: {error}") from error
    if len(rows) != len(panel):
        raise ValueError(f"Incomplete panel: {len(rows)}/{len(panel)}")
    if len({row["endpoint"] for row in rows.values()}) != 1:
        raise ValueError("Mixed endpoints in input")
    for row in rows.values():
        if row["model"] != edit_study.MODELS[model]:
            raise ValueError("Mixed models in input")
        if any(
            type(row["usage"].get(key)) is not int or row["usage"][key] < 0
            for key in ("prompt_tokens", "completion_tokens")
        ):
            raise ValueError(f"Invalid token counts: {row['key']}")
    return panel, rows


def _summary(group: list[edit_study.Trial], rows: dict[str, dict]) -> dict:
    counts = {score: sum(rows[trial.key]["scores"][score] for trial in group) for score in SCORES}
    counts["wrong_compliant_value"] = sum(
        row["scores"]["compliant"] and not row["scores"]["correct"] and not row["scores"]["no_candidate"]
        for row in (rows[trial.key] for trial in group)
    )
    prompt = sum(rows[trial.key]["usage"]["prompt_tokens"] for trial in group)
    completion = sum(rows[trial.key]["usage"]["completion_tokens"] for trial in group)
    return {
        "n": len(group),
        "counts": counts,
        "finish_reasons": dict(Counter(rows[trial.key]["finish"] for trial in group)),
        "truncated": sum(rows[trial.key]["finish"] == "length" for trial in group),
        "tokens": {
            "prompt": prompt,
            "completion": completion,
            "total": prompt + completion,
            "per_reply": (prompt + completion) / len(group),
        },
    }


def _comparison(group: list[edit_study.Trial], rows: dict[str, dict], left: str, right: str) -> dict:
    arms = {left: {}, right: {}}
    for trial in group:
        if trial.case.variant in arms:
            level = dict(trial.case.metadata)["level"]
            arms[trial.case.variant][trial.case.case_id] = (
                f"{trial.case.domain}/{level}",
                bool(rows[trial.key]["scores"]["correct"]),
            )
    paired = edit_report._paired(arms[left], arms[right])
    left_pass = paired["left"]["correct"]
    left_fail = paired["left"]["total"] - left_pass
    paired["loss_given_left_correct"] = {
        "count": paired["losses"],
        "total": left_pass,
        "rate": paired["losses"] / left_pass if left_pass else None,
    }
    paired["rescue_given_left_wrong"] = {
        "count": paired["wins"],
        "total": left_fail,
        "rate": paired["wins"] / left_fail if left_fail else None,
    }
    return paired


def report(path: Path, model: str, split: str) -> dict:
    """Produce per-variant and paired metrics stratified by domain and level."""
    panel, rows = validated_rows(path, model, split)
    cells = defaultdict(list)
    for trial in panel:
        level = dict(trial.case.metadata)["level"]
        cells[(trial.case.domain, level)].append(trial)

    subsets = {"all": panel}
    subsets.update(
        {
            f"domain/{domain}": [trial for (d, _), group in cells.items() if d == domain for trial in group]
            for domain in core_tasks.DOMAINS
        }
    )
    subsets.update(
        {
            f"level/{level}": [trial for (_, l), group in cells.items() if l == str(level) for trial in group]
            for level in (1, 2, 3)
        }
    )
    subsets.update(
        {
            f"domain/{domain}/level/{level}": cells[(domain, str(level))]
            for domain in core_tasks.DOMAINS
            for level in (1, 2, 3)
        }
    )
    result = {
        "source": str(path),
        "model": edit_study.MODELS[model],
        "split": split,
        "validated_trials": len(rows),
        "notes": [
            "Natural-answer correctness is a last-candidate proxy; inspect examples.",
            "Last-candidate and multiple-candidate markers can count mentions as answers and are secondary diagnostics.",
            "Wrong compliant values require a normal stop, a compliant output, and at least one detected candidate.",
            "Intervals resample matched base cases within domain and level.",
            "Token counts cover input and output tokens and do not estimate financial cost.",
        ],
        "variants": {},
        "comparisons": {},
    }
    for variant in study.VARIANTS:
        result["variants"][variant] = {
            name: _summary([trial for trial in group if trial.case.variant == variant], rows)
            for name, group in subsets.items()
        }
    for left, right in PAIRS:
        result["comparisons"][f"{right}_vs_{left}"] = {
            name: _comparison(group, rows, left, right) for name, group in subsets.items()
        }
    return result


@click.command()
@click.argument("path", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--model", type=click.Choice(tuple(edit_study.MODELS)), required=True)
@click.option("--split", type=click.Choice(("dev", "heldout")), required=True)
def main(path: Path, model: str, split: str) -> None:
    """Validate PATH and print a paired capability scorecard as JSON."""
    try:
        click.echo(json.dumps(report(path, model, split), indent=2, sort_keys=True))
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
