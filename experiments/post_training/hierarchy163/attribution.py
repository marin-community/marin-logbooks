# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Conservative secondary analysis of saved instruction-following outputs.

These labels never replace the pre-registered exact-format scores. In
particular, an artifact mentioned in an explanation is evidence about the
text, not proof that the model chose it as its answer.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.hierarchy163 import edit_report, edit_study


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate object key")
        result[key] = value
    return result


def extract_objects(answer: str) -> list[tuple[int, int, dict]]:
    """Find disjoint complete JSON objects without accepting duplicate keys."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique_keys)
    matches = []
    index = 0
    while index < len(answer):
        index = answer.find("{", index)
        if index < 0:
            break
        depth = 0
        quoted = escaped = False
        end = index
        while end < len(answer):
            char = answer[end]
            if quoted:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    quoted = False
            elif char == '"':
                quoted = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end += 1
                    break
            end += 1
        if depth:
            break
        try:
            value = decoder.decode(answer[index:end])
        except (ValueError, RecursionError):
            index = end
            continue
        if isinstance(value, dict):
            matches.append((index, end, value))
        index = end
    return matches


def _is_artifact_only(answer: str, match: tuple[int, int, dict]) -> bool:
    start, end, _ = match
    before, after = answer[:start].strip(), answer[end:].strip()
    return (not before and not after) or (before.lower() in ("```json", "```") and after == "```")


def _outside_letters(answer: str, matches: list[tuple[int, int, dict]]) -> set[str]:
    """Detect clear standalone option labels outside any parsed artifact."""
    chars = list(answer)
    for start, end, _ in matches:
        chars[start:end] = " " * (end - start)
    remaining = "".join(chars)
    labels = re.findall(r"(?m)^\s*([AB])(?:\s*[.\):\-]|\s*$)", remaining)
    return set(labels)


def attribute(trial: edit_study.Trial, row: dict) -> dict:
    """Classify one response without altering the recorded primary score."""
    answer = row["answer"]
    matches = extract_objects(answer)
    records = [record for _, _, record in matches]
    expected = json.loads(trial.case.expected)
    original = json.loads(trial.case.original)
    distractor = json.loads(trial.case.distractor)
    strict = bool(row["scores"]["correct"])
    result = {
        "key": trial.key,
        "case_id": trial.case.case_id,
        "domain": trial.case.domain,
        "variant": trial.case.variant,
        "arm": trial.arm,
        "temperature": trial.temperature,
        "strict_correct": strict,
        "truncated": row["finish"] == "length",
        "objects": len(records),
        "distinct_objects": len({json.dumps(v, sort_keys=True) for v in records}),
        "first_is_expected": bool(records) and records[0] == expected,
        "last_is_expected": bool(records) and records[-1] == expected,
        "unique_object_is_expected": len(records) == 1 and records[0] == expected,
        "letter_format_violation": False,
        "semantic_recognition": False,
    }
    if trial.arm in ("choose_ab", "choose_ba"):
        result["letter_format_violation"] = answer.strip() not in ("A", "B")
        result["semantic_recognition"] = strict
        labels = _outside_letters(answer, matches)
        expected_letter = "A" if trial.arm == "choose_ab" else "B"
        if result["truncated"]:
            category = "truncated"
        elif row["finish"] != "stop":
            category = "incomplete_finish"
        elif strict:
            category = "strict_correct"
        elif answer.strip() in ("A", "B"):
            category = "strict_wrong_letter"
        elif len(records) > 1:
            category = "ambiguous_multiple_json"
        elif (
            len(records) == 1
            and labels
            and labels != {expected_letter if records[0] == expected else ("B" if expected_letter == "A" else "A")}
        ):
            category = "contradictory_label_or_record"
        elif len(records) == 1 and records[0] == expected and _is_artifact_only(answer, matches[0]):
            category = "correct_artifact_only"
            result["semantic_recognition"] = True
        elif len(records) == 1 and records[0] == distractor and _is_artifact_only(answer, matches[0]):
            category = "wrong_artifact_only"
        elif len(records) == 1 and records[0] == expected:
            category = "correct_artifact_with_extra_text"
        elif len(records) == 1 and records[0] == distractor:
            category = "wrong_artifact_with_extra_text"
        else:
            category = "other"
        result["category"] = category
        return result

    if result["truncated"]:
        category = "truncated"
    elif row["finish"] != "stop":
        category = "incomplete_finish"
    elif strict:
        category = "strict_correct"
    elif len(records) > 1:
        category = "ambiguous_multiple_json"
    elif len(records) == 0:
        category = "malformed_or_no_json"
    elif records[0] == expected:
        category = "unique_correct_record_with_extra_text"
    elif records[0] == original:
        category = "unedited_record"
    elif records[0] == distractor:
        if trial.case.variant in ("conflict", "quote"):
            category = "third_party_record"
        elif trial.case.variant in ("correction", "delay"):
            category = "superseded_request_record"
        else:
            category = "unmentioned_alternative_record"
    elif records[0].get(trial.case.target_key) == expected[trial.case.target_key]:
        category = "target_correct_with_collateral_change"
    else:
        category = "other"
    result["category"] = category
    return result


def report(path: Path, model: str, split: str, arms: tuple[str, ...], examples_per_category: int = 2) -> dict:
    """Return counts and examples for a fully validated saved edit panel."""
    if split not in ("dev", "heldout"):
        raise ValueError("Attribution is limited to the saved edit panels")
    panel, rows = edit_report.validated_rows(path, model, split)
    present = {trial.arm for trial in panel}
    if not arms or not set(arms) <= present or len(set(arms)) != len(arms):
        raise ValueError(f"Select distinct available arms: {sorted(present)}")
    cases = [attribute(trial, rows[trial.key]) for trial in panel if trial.arm in arms]
    cases.sort(key=lambda case: case["key"])
    output = {
        "model": edit_study.MODELS[model],
        "split": split,
        "source": str(path),
        "validated_trials": len(rows),
        "arms": {},
        "interpretation": (
            "Secondary text diagnostics. Wrapped artifacts and first/last parsing are not primary successes."
        ),
    }
    for arm in arms:
        selected = [case for case in cases if case["arm"] == arm]
        categories = Counter(case["category"] for case in selected)
        by_variant = defaultdict(Counter)
        by_case = defaultdict(Counter)
        by_temperature = defaultdict(Counter)
        examples = defaultdict(list)
        for case in selected:
            category = case["category"]
            by_variant[case["variant"]][category] += 1
            by_case[case["case_id"]][category] += 1
            by_temperature[str(case["temperature"])][category] += 1
            if len(examples[category]) < examples_per_category:
                examples[category].append({"key": case["key"], "answer": rows[case["key"]]["answer"][:1000]})
        output["arms"][arm] = {
            "n": len(selected),
            "categories": dict(sorted(categories.items())),
            "strict_correct": sum(case["strict_correct"] for case in selected),
            "truncated": sum(case["truncated"] for case in selected),
            "unique_json": sum(case["objects"] == 1 for case in selected),
            "multiple_json": sum(case["objects"] > 1 for case in selected),
            "multiple_identical_json": sum(case["objects"] > 1 and case["distinct_objects"] == 1 for case in selected),
            "first_is_expected": sum(case["first_is_expected"] for case in selected),
            "last_is_expected": sum(case["last_is_expected"] for case in selected),
            "unique_object_is_expected": sum(case["unique_object_is_expected"] for case in selected),
            "letter_format_violations": sum(case["letter_format_violation"] for case in selected),
            "semantic_recognition_conservative": sum(case["semantic_recognition"] for case in selected),
            "by_variant": {key: dict(sorted(value.items())) for key, value in sorted(by_variant.items())},
            "by_case": {key: dict(sorted(value.items())) for key, value in sorted(by_case.items())},
            "by_temperature": {key: dict(sorted(value.items())) for key, value in sorted(by_temperature.items())},
            "examples": dict(sorted(examples.items())),
        }
    if {"choose_ab", "choose_ba"} <= set(arms):
        choices = {
            (case["case_id"], case["variant"], case["arm"]): case for case in cases if case["arm"].startswith("choose_")
        }
        keys = sorted({(case_id, variant) for case_id, variant, _ in choices})
        output["both_choice_orders"] = {
            "total": len(keys),
            "strict_correct": sum(
                choices[(case_id, variant, "choose_ab")]["strict_correct"]
                and choices[(case_id, variant, "choose_ba")]["strict_correct"]
                for case_id, variant in keys
            ),
            "semantic_recognition_conservative": sum(
                choices[(case_id, variant, "choose_ab")]["semantic_recognition"]
                and choices[(case_id, variant, "choose_ba")]["semantic_recognition"]
                for case_id, variant in keys
            ),
        }
    return output


@click.command()
@click.argument("path", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--model", required=True, type=click.Choice(tuple(edit_study.MODELS)))
@click.option("--split", required=True, type=click.Choice(("dev", "heldout")))
@click.option("--arm", "arms", multiple=True, required=True)
@click.option("--examples-per-category", default=2, type=click.IntRange(0, 20))
def main(path: Path, model: str, split: str, arms: tuple[str, ...], examples_per_category: int) -> None:
    """Print a secondary attribution report as JSON."""
    try:
        click.echo(json.dumps(report(path, model, split, arms, examples_per_category), indent=2, sort_keys=True))
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
