# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Collect and compare answers under an equal total generation cap."""

import asyncio
import json
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, state_tasks
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

CONTRASTS = (
    ("single", "clean"),
    ("retain", "clean"),
    ("single", "clean_consistent"),
    ("inline", "clean_consistent"),
    ("retain_consistent", "clean_consistent"),
    ("single", "inline_answer"),
    ("single", "retain"),
    ("single", "inline"),
    ("single", "control"),
    ("control", "clean"),
    ("single_unordered", "clean_unordered"),
)


def _score(trial: state_tasks.Trial, row: dict, target: str, foil: str) -> progress.Outcome:
    r = trial.request
    value = row["answer"].strip()
    return report._outcome(row, r.case_id, r.level, value == target, value == foil)


def _set_score(trial: state_tasks.Trial, row: dict) -> progress.Outcome:
    if trial.request.domain == "invoice":
        return _score(trial, row, trial.target, trial.foil)
    value = "".join(sorted("".join(row["answer"].split())))
    return _score(trial, dict(row, answer=value), trial.target, trial.foil)


def _compose(selection: progress.Outcome, answer: progress.Outcome) -> progress.Outcome:
    return replace(
        answer,
        prompt_tokens=selection.prompt_tokens + answer.prompt_tokens,
        response_tokens=selection.response_tokens + answer.response_tokens,
    )


def outcomes(t: state_tasks.Trial, rows: dict) -> dict[str, progress.Outcome]:
    """Preserve the denominator when a first stage fails and charge both calls for each method."""
    r = t.request
    select = rows[r.initial("select").id]
    amount = state_tasks.selected(r, select)
    foil = next(v for v in r.clean if v != t.amount)
    selected = _score(t, select, t.amount, foil)
    single = rows[r.initial("single").id]
    inline = rows[r.initial("inline").id]
    control = rows[r.resolved("control", t.amount).id]
    estimates = {
        "select": selected,
        "single": _score(t, single, t.target, t.foil),
        "single_unordered": _set_score(t, single),
        "inline": _score(t, inline, f"{t.amount}|{t.target}", f"{foil}|{t.foil}"),
        "inline_answer": _score(t, dict(inline, answer=inline["answer"].partition("|")[2]), t.target, t.foil),
        "control": _score(t, control, t.target, t.foil),
    }
    for label in ("clean", "retain"):
        if amount is None:
            failed = replace(selected, finish="invalid" if selected.finish == "stop" else selected.finish)
            estimates[label] = failed
            estimates[label + "_unordered"] = failed
        else:
            row = rows[r.followup(label, amount).id]
            estimates[label] = _compose(selected, _score(t, row, t.target, t.foil))
            estimates[label + "_unordered"] = _compose(selected, _set_score(t, row))
        estimates[label + "_consistent"] = replace(
            estimates[label], correct=selected.correct and estimates[label].correct
        )
    return estimates


def describe(trials: list[state_tasks.Trial], rows: dict) -> dict:
    """Pair complete problems within level. Reject an incomplete rule pair."""
    if len({t.request.domain for t in trials}) != 1:
        raise ValueError("Report each domain separately")
    if {t.request.rule for t in trials} != set(state_tasks.RULES):
        raise ValueError("Missing outcomes for a rule")
    measured: dict[str, report.Suite] = {rule: defaultdict(list) for rule in state_tasks.RULES}
    invalid = Counter()
    for trial in trials:
        r = trial.request
        if state_tasks.selected(r, rows[r.initial("select").id]) is None:
            invalid[r.rule] += 1
        for label, value in outcomes(trial, rows).items():
            measured[r.rule][label].append(value)
    measured["both"] = {
        label: progress.all_pass({rule: group[label] for rule, group in measured.items()}) for label in measured["keep"]
    }
    return {
        "invalid_selection": dict(invalid),
        "scores": {rule: {k: progress.counts(v) for k, v in group.items()} for rule, group in measured.items()},
        "by_level": {
            level: {k: progress.counts([o for o in v if o.stratum == level]) for k, v in measured["both"].items()}
            for level in sorted({t.request.level for t in trials})
        },
        "paired": {
            rule: {a + "_to_" + b: progress.paired(group[a], group[b]) for a, b in CONTRASTS}
            for rule, group in measured.items()
        },
    }


def collect_or_load(
    directory: Path, plan: list[evaluation.Panel], binding: client.Binding, endpoint: str, workers: int, mode: str
) -> dict:
    """Verify requests on both collection and rescore, including the follow-up panel identities."""
    rows = {}
    for panel in plan:
        identity = client._panel_identity(panel.tasks, binding, panel.budget, endpoint)
        click.echo(f"{panel.name} {len(panel.tasks)} {identity}")
    if mode == "preview":
        return rows
    if mode == "collect":
        pending = [
            p
            for p in plan
            if len(client.load_rows(directory / f"{p.name}.jsonl", p.tasks, binding, p.budget, endpoint)) != len(p.tasks)
        ]
        if pending:
            asyncio.run(evaluation.run(pending, binding, endpoint, directory, workers))
    for panel in plan:
        data = client.load_rows(directory / f"{panel.name}.jsonl", panel.tasks, binding, panel.budget, endpoint)
        if len(data) != len(panel.tasks) or rows.keys() & data.keys():
            raise ValueError(f"Incomplete or overlapping panel {panel.name}")
        if any(v for row in data.values() for name, v in row["flags"].items() if name.endswith("_exceeded")):
            raise ValueError(f"Budget violation in {panel.name}")
        rows.update(data)
    return rows


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(min=1), default=48)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Compare live two-call strategies with the same greedy model on fresh requests."""
    trials = state_tasks.study()
    requests = [t.request for t in trials]
    binding = evaluation.model(receipt)
    control = state_tasks.control_panel(trials)
    digest = state_tasks.branch_digest(requests)
    click.echo(f"branches {digest}")
    initial = state_tasks.initial_panels(requests)
    if mode == "preview":
        collect_or_load(directory, [*initial, control], binding, endpoint, workers, mode)
        return
    rows = collect_or_load(directory, initial, binding, endpoint, workers, mode)
    next_panels = state_tasks.contingent_panels(requests, rows)
    if not next_panels and any((directory / f"{p}.jsonl").exists() for p in ("clean", "retain")):
        raise ValueError("Unexpected follow-up for an entirely invalid selection panel")
    rows.update(collect_or_load(directory, [*next_panels, control], binding, endpoint, workers, mode))
    if mode == "report":
        scores = {
            domain: describe([t for t in trials if t.request.domain == domain], rows)
            for domain in ("library", "invoice")
        }
        result = {"branches": digest, "requests": len(rows), "domains": scores}
        (directory / "state.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
