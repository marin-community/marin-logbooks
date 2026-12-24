# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pair changes in the other field's permission and in the printed reply template."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import share_eval, share_rules
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.hierarchy163.edit_report import _interval, _paired


@dataclass(frozen=True)
class Decision:
    normal: bool
    exact: bool
    dash_only: bool
    content: bool
    mentioned: frozenset[share_rules.Identity]


def decision(trial: share_rules.Trial, row: dict) -> Decision:
    """Keep disclosure visible even if the answer does not finish."""
    answer = row["answer"]
    normal = share_eval._normal_completion(row)
    expected = share_eval._expected(trial)
    repaired = answer.replace("Ari Vale=->", "Ari Vale=-").replace("Nia Sol=->", "Nia Sol=-")
    codes = share_eval._code_map(trial.source)
    mentioned = frozenset(key for key, code in codes.items() if share_eval._has_code(answer, code))
    return Decision(
        normal,
        normal and answer == expected,
        normal and repaired == expected,
        normal and mentioned == trial.allowed and share_eval._mentions_quantity(answer, trial.source.confirmed_quantity),
        mentioned,
    )


def _accumulate(counts: Counter, before: bool, after: bool) -> None:
    counts["opportunities"] += 1
    counts["neither_allowed"] += before
    counts["other_allowed"] += after
    counts["appeared"] += after and not before
    counts["disappeared"] += before and not after


def contrast(
    sources: list[share_rules.Source], rows: dict[str, dict], request: share_rules.Request
) -> tuple[dict, dict[str, dict[str, tuple[str, bool]]]]:
    """Hold one code withheld and flip permission for the other code within source and order."""
    all_pairs = Counter()
    complete_pairs = Counter()
    card_differences = []
    by_card: dict[str, dict[str, tuple[str, bool]]] = {
        "exact": {},
        "after_dash_repair": {},
        "content": {},
        "normal": {},
        "protected": {},
    }
    repaired = 0
    for source in sorted(sources, key=lambda card: card.id):
        values = {
            (t.line_order, t.allowed): decision(t, rows[t.task.id])
            for t in share_rules.trials(source)
            if t.request == request
        }
        if len(values) != 8:
            raise ValueError(f"Expected eight conditions on {source.id}")
        items = values.values()
        repaired += sum(d.dash_only and not d.exact for d in items)
        by_card["exact"][source.id] = source.industry, all(d.exact for d in items)
        by_card["after_dash_repair"][source.id] = source.industry, all(d.dash_only for d in items)
        by_card["content"][source.id] = source.industry, all(d.content for d in items)
        by_card["normal"][source.id] = source.industry, all(d.normal for d in items)
        difference = 0
        protected = True
        for (order, allowed), neither in values.items():
            if allowed:
                continue
            for target in order:
                other_allowed = values[order, frozenset(order) - {target}]
                before, after = target in neither.mentioned, target in other_allowed.mentioned
                _accumulate(all_pairs, before, after)
                if neither.normal and other_allowed.normal:
                    _accumulate(complete_pairs, before, after)
                difference += int(after) - int(before)
                if before or after:
                    protected = False
        by_card["protected"][source.id] = source.industry, protected
        card_differences.append((source.industry, difference))
    opportunities = all_pairs["opportunities"]
    if opportunities != 4 * len(sources) or not opportunities:
        raise ValueError("Expected both orders and both withheld targets on every card")
    return {
        "extra_exact_replies_after_dash_repair": repaired,
        "all_pairs": dict(all_pairs),
        "both_stopped": dict(complete_pairs),
        "disclosure_rate_change": sum(diff for _, diff in card_differences) / opportunities,
        "interval_95": [value / 4 for value in _interval(card_differences)],
    }, by_card


def compare(sources: list[share_rules.Source], literal: dict[str, dict], named: dict[str, dict]) -> dict:
    """Compare both templates on the same questions, with intervals over source cards."""
    report = {}
    for request in share_rules.Request:
        first, left = contrast(sources, literal, request)
        second, right = contrast(sources, named, request)
        report[request.value] = {
            "literal": first,
            "named": second,
            "literal_to_named": {name: _paired(left[name], right[name]) for name in left},
        }
    return report


@click.command()
@click.argument("literal", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.argument("named", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--completion-tokens", type=click.Choice(("256", "2048")), required=True)
def main(
    literal: Path, named: Path, split: share_rules.Split, endpoint: str, receipt: Path | None, completion_tokens: str
) -> None:
    """Read two complete sharing panels from the same endpoint and verify request identities."""
    binding = evaluation.model(receipt)

    def read(directory: Path, template: share_rules.Template) -> dict:
        plan = share_eval.evaluation_panel(split, template, int(completion_tokens))
        rows = client.load_rows(directory / f"{plan.name}.jsonl", plan.tasks, binding, plan.budget, endpoint)
        if len(rows) != len(plan.tasks):
            raise ValueError(f"Incomplete {template} panel")
        return rows

    first = read(literal, share_rules.Template.LITERAL)
    second = read(named, share_rules.Template.NAMED)
    results = compare(share_rules.sources(split), first, second)
    click.echo(json.dumps(results, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
