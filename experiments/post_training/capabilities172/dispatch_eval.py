# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare direct outputs with decisions routed to independent, paired solves."""

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import dispatch, progress, state_eval
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

CONTRASTS = (
    ("direct", "action"),
    ("field", "action"),
    ("amount", "action"),
    ("field", "amount"),
    ("direct", "field"),
    ("direct", "clean"),
    ("action_decision", "action"),
    ("field_decision", "action_decision"),
    ("amount_decision", "action_decision"),
    ("action", "reversed_action"),
)


def outcomes(example: dispatch.Example, rows: dict) -> dict[str, progress.Outcome]:
    """Charge the chosen branch only, keeping errors and missing decisions in the denominator."""
    b, t = example.branch, example.truth
    r = b.request
    stratum = f"{r.domain}/{r.level}"

    def answer(row: dict) -> progress.Outcome:
        value = row["answer"].strip()
        return report._outcome(row, r.case_id, stratum, value == t.target, value == t.foil)

    result = {"clean": answer(rows[dispatch.resolved(r, t.amount).id])}
    for method in dispatch.Method:
        row = rows[b.task(method).id]
        name = method.value
        if method == dispatch.Method.DIRECT:
            result[name] = answer(row)
            continue
        n = b.selected(method, row)
        decision = report._outcome(row, r.case_id, stratum, n == t.amount, n is not None and n != t.amount)
        result[name + "_decision"] = decision
        if n is None:
            failed = replace(decision, finish="invalid" if decision.finish == "stop" else decision.finish)
            result[name] = result[name + "_answer"] = failed
        else:
            solved = answer(rows[dispatch.resolved(r, n).id])
            result[name + "_answer"] = state_eval._compose(decision, solved)
            result[name] = replace(result[name + "_answer"], correct=decision.correct and solved.correct)
    return result


def groups(examples: list[dispatch.Example], rows: dict) -> dict[str, dict[str, list[progress.Outcome]]]:
    """Pair both policies within submitter and then cross both submitting teams."""
    cells = defaultdict(lambda: defaultdict(list))
    for ex in examples:
        b = ex.branch
        key = f"{b.writer}/{b.request.rule}"
        for k, v in outcomes(ex, rows).items():
            cells[key][k].append(v)
    names = tuple(cells["primary/keep"])
    for slot in dispatch.WRITERS:
        for name in names:
            cells[slot][name] = progress.all_pass({rule: cells[f"{slot}/{rule}"][name] for rule in ("keep", "update")})
    for name in names:
        cells["both_writers"][name] = progress.all_pass({w: cells[w][name] for w in dispatch.WRITERS})
    for values in cells.values():
        for key in ("action", "amount"):
            for suffix in ("", "_decision"):
                values[key + "_ordered" + suffix] = progress.all_pass(
                    {side: values[side + key + suffix] for side in ("", "reversed_")}
                )
    return {name: dict(g) for name, g in cells.items()}


def summarize(examples: list[dispatch.Example], rows: dict) -> dict:
    summaries = {}
    for domain in ["pooled", *sorted({e.branch.request.domain for e in examples})]:
        selected = [e for e in examples if domain == "pooled" or e.branch.request.domain == domain]
        cells = groups(selected, rows)
        paired = cells["primary"]
        summaries[domain] = {
            "counts": {cell: {key: progress.counts(values) for key, values in g.items()} for cell, g in cells.items()},
            "contrasts": {
                f"{right}_vs_{left}": progress.paired(paired[left], paired[right]) for left, right in CONTRASTS
            },
        }
    return {
        "observed_usage": {
            k: sum(row["usage"][k] for row in rows.values()) for k in ("prompt_tokens", "completion_tokens")
        },
        "domains": summaries,
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(min=1), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Replay the exact public decision against independently collected clean problems."""
    examples = dispatch.study()
    plan = dispatch.panels([e.branch for e in examples])
    rows = state_eval.collect_or_load(directory, plan, evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "dispatch.json").write_text(
            json.dumps(summarize(examples, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
