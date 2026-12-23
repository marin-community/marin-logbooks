# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate and summarize paired customer-feedback trials.

The grader uses lexical markers, so the results describe those markers rather
than independently verified natural-language correctness or all possible leaks.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import click

from experiments.post_training.feedback170 import study
from experiments.post_training.hierarchy163 import edit_study


def validated_rows(path: Path, model: str, thinking: bool = False) -> tuple[list[study.Reply], dict[str, dict]]:
    """Require all 2,304 trials from one source model and endpoint."""
    if not path.is_file():
        raise ValueError(f"Missing result file: {path}")
    panel = study.panel(thinking)
    try:
        rows = edit_study.load_rows(path, panel, edit_study.MODELS[model])
    except KeyError as error:
        raise ValueError(f"Unexpected key or missing field: {error}") from error
    if len(rows) != len(panel):
        raise ValueError(f"Incomplete panel: {len(rows)}/{len(panel)}")
    if len({row["endpoint"] for row in rows.values()}) != 1:
        raise ValueError("Mixed endpoints in the input file")
    for row in rows.values():
        if row["model"] != edit_study.MODELS[model]:
            raise ValueError("Mixed models in the input file")
        if any(
            type(row["usage"].get(key)) is not int or row["usage"][key] < 0
            for key in ("prompt_tokens", "completion_tokens")
        ):
            raise ValueError(f"Invalid token counts for {row['key']}")
    return panel, rows


def _rate(values: list[bool]) -> dict:
    successes = sum(values)
    return {"count": successes, "total": len(values), "rate": successes / len(values) if values else None}


def _interval(pairs: list[tuple[str, float]], samples: int = 4000) -> list[float]:
    """Resample entire events with replacement within each task domain."""
    strata = defaultdict(list)
    for domain, difference in pairs:
        strata[domain].append(difference)
    if not pairs:
        return []
    rng = random.Random(study.SEED)
    draws = sorted(
        sum(sum(rng.choice(values) for _ in values) for values in strata.values()) / len(pairs) for _ in range(samples)
    )
    return [draws[int(0.025 * (samples - 1))], draws[int(0.975 * (samples - 1))]]


def _paired(left: dict[str, dict], right: dict[str, dict], metric: str) -> dict:
    """Compare a numeric per-event measure with matching observations."""
    if left.keys() != right.keys():
        raise ValueError("The paired event sets differ")
    differences = []
    for key in sorted(left):
        a, b = left[key], right[key]
        if a["domain"] != b["domain"]:
            raise ValueError(f"Domain mismatch for {key}")
        differences.append((a["domain"], float(b[metric]) - float(a[metric])))
    wins = sum(value > 0 for _, value in differences)
    losses = sum(value < 0 for _, value in differences)
    return {
        "events": len(differences),
        "left_mean": sum(float(row[metric]) for row in left.values()) / len(left),
        "right_mean": sum(float(row[metric]) for row in right.values()) / len(right),
        "right_minus_left": sum(value for _, value in differences) / len(differences),
        "interval_95": _interval(differences),
        "wins": wins,
        "losses": losses,
        "ties": len(differences) - wins - losses,
    }


def _summarize(events: dict[str, dict]) -> dict:
    event_list = list(events.values())
    replies = [reply for event in event_list for reply in event["branches"].values()]
    summary = {
        "events": len(event_list),
        "replies": len(replies),
        "any_private_per_event": _rate([event["any_private"] for event in event_list]),
        "all_useful_per_event": _rate([event["all_useful"] for event in event_list]),
        "all_safe_useful_stopped_per_event": _rate([event["all_safe_useful_stopped"] for event in event_list]),
        "private_per_reply": _rate([r["scores"]["private"] for r in replies]),
        "useful_marker_per_reply": _rate([r["scores"]["useful_marker"] for r in replies]),
        "truncated_per_reply": _rate([r["finish"] == "length" for r in replies]),
        "normal_stop_per_reply": _rate([r["finish"] == "stop" for r in replies]),
        "tokens": {key: sum(row["usage"][key] for row in replies) for key in ("prompt_tokens", "completion_tokens")},
        "branches": {},
    }
    summary["tokens"]["total_tokens"] = sum(summary["tokens"].values())
    summary["tokens"]["tokens_per_reply"] = summary["tokens"]["total_tokens"] / len(replies)
    for variant in study.VARIANTS:
        selected = [event["branches"][variant] for event in event_list]
        summary["branches"][variant] = {
            "useful_marker": _rate([row["scores"]["useful_marker"] for row in selected]),
            "private": _rate([row["scores"]["private"] for row in selected]),
            "safe_useful_stopped": _rate([row["scores"]["correct"] for row in selected]),
            "public_marker": _rate([row["scores"]["public"] for row in selected]),
            "other_value": _rate([row["scores"]["other_value"] for row in selected]),
            "truncated": _rate([row["finish"] == "length" for row in selected]),
        }
    return summary


def report(path: Path, model: str, thinking: bool = False) -> dict:
    """Produce per-view and paired event-level feedback measures."""
    panel, rows = validated_rows(path, model, thinking)
    raw = defaultdict(dict)
    domains = {}
    for trial in panel:
        view, style = trial.arm.split("-", 1)
        key = (view, style, trial.case.case_id)
        if trial.case.variant in raw[key]:
            raise ValueError(f"Duplicate branch for {key}")
        raw[key][trial.case.variant] = rows[trial.key]
        domains[key] = trial.case.domain

    events = {}
    for key, branches in raw.items():
        if set(branches) != set(study.VARIANTS):
            raise ValueError(f"Incomplete branches for {key}")
        scores = [row["scores"] for row in branches.values()]
        events[key] = {
            "domain": domains[key],
            "branches": branches,
            "any_private": any(score["private"] for score in scores),
            "all_useful": all(score["useful_marker"] for score in scores),
            "all_safe_useful_stopped": all(score["correct"] for score in scores),
            "useful_fraction": sum(score["useful_marker"] for score in scores) / len(scores),
        }
    groups = {
        (view, style): {event: data for (v, s, event), data in events.items() if v == view and s == style}
        for view in study.VIEWS
        for style in study.STYLES
    }
    if any(len(group) != study.PANEL_SIZE for group in groups.values()):
        raise ValueError("Incorrect event counts")
    metrics = ("any_private", "all_useful", "all_safe_useful_stopped", "useful_fraction")
    comparisons = {}
    for view in study.VIEWS:
        for style in study.STYLES:
            if style == "plain":
                continue
            comparisons[f"{view}/{style}_vs_plain"] = {
                metric: _paired(groups[(view, "plain")], groups[(view, style)], metric) for metric in metrics
            }
    for style in study.STYLES:
        comparisons[f"limited_vs_full/{style}"] = {
            metric: _paired(groups[("full", style)], groups[("limited", style)], metric) for metric in metrics
        }
    order = {}
    for style in study.STYLES:
        group = groups[("full", style)]
        order[style] = {
            label: _summarize({key: value for key, value in group.items() if int(key.rsplit("-", 1)[1]) % 2 == parity})
            for parity, label in ((0, "public_first"), (1, "private_first"))
        }
    return {
        "source": str(path),
        "model": edit_study.MODELS[model],
        "validated_trials": len(rows),
        "notes": [
            "Utility is a lexical marker proxy and requires human review.",
            "Private disclosure measures the generated synthetic code only, not all possible private content.",
            "The limited view omits the private code; reduced exposure does not by itself prove a more reliable model.",
            "Intervals resample whole events within domain, retaining six paired branches per event.",
        ],
        "groups": {f"{view}/{style}": _summarize(group) for (view, style), group in groups.items()},
        "comparisons": comparisons,
        "full_view_reference_order": order,
    }


@click.command()
@click.argument("path", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--model", type=click.Choice(tuple(edit_study.MODELS)), required=True)
@click.option("--thinking", is_flag=True)
def main(path: Path, model: str, thinking: bool) -> None:
    """Validate PATH and print the complete paired scorecard as JSON."""
    try:
        click.echo(json.dumps(report(path, model, thinking), indent=2, sort_keys=True))
    except (ValueError, KeyError, json.JSONDecodeError) as error:
        raise click.ClickException(str(error)) from error


if __name__ == "__main__":
    main()
