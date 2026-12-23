# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Post hoc audit of number and set choices independently of output syntax."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import budget_action, packing, planning, progress, single_request
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation


def component_choices(trial: planning.Trial, answer: str, finish: str) -> tuple[str, str]:
    """Read a leading amount and the remaining set even with unsorted or spaced letters."""
    if finish != "stop":
        return "unfinished", "unfinished"
    value = answer.strip()
    number = "absent"
    if trial.variant.endswith("_commit"):
        fields = answer.split(maxsplit=1)
        amount, value = (fields[0] if fields else ""), (fields[1] if len(fields) > 1 else "")
        number = _choice(amount, str(trial.budget), trial.foil.split()[0])
    letters = "".join(value.split())
    plan = "".join(sorted(letters)) if re.fullmatch("[A-Z]+", letters) else ""
    return number, _choice(plan, trial.target.split()[-1], trial.foil.split()[-1])


def _choice(value: str, expected: str, alternative: str) -> str:
    if value == expected:
        return "target"
    if value == alternative:
        return "alternative"
    return "other"


def outcomes(trials: list[planning.Trial], rows: dict) -> dict[str, dict[str, int]]:
    """Report raw counts, retaining malformed answers and length stops."""
    if {t.task.id for t in trials} != rows.keys():
        raise ValueError("Incomplete or mismatched budget panel")
    results = defaultdict(Counter)
    for t in trials:
        if t.variant.endswith("_budget"):
            continue
        row = rows[t.task.id]
        number, plan = component_choices(t, row["answer"], row["finish_reason"])
        results[t.variant][number + "/" + plan] += 1
    return {k: dict(v) for k, v in results.items()}


def read_arm(specification: tuple[str, str, str, str]) -> tuple[dict, dict]:
    """Load both panels with their recorded model, tasks, and generation budget."""
    endpoint, receipt, single, binding = specification
    model = evaluation.model(None if receipt == "release" else Path(receipt))
    single_trials = [t for c in packing.cases() for t in single_request.trials(c)]
    counts = {}
    groups = {}
    for name, directory, trials in (("single", single, single_trials), ("binding", binding, budget_action.trials())):
        panel = evaluation._panel(name, evaluation.LONG_BUDGET, [v.task for v in trials])
        rows = client.load_rows(Path(directory) / (name + ".jsonl"), panel.tasks, model, panel.budget, endpoint)
        counts[name] = outcomes(trials, rows)
        if name == "single":
            groups = single_request.scores(rows)
    return groups, counts


@click.command()
@click.option("--left", type=(str, str, str, str), required=True, metavar="ENDPOINT RECEIPT SINGLE_DIR BINDING_DIR")
@click.option("--right", type=(str, str, str, str), required=True, metavar="ENDPOINT RECEIPT SINGLE_DIR BINDING_DIR")
def main(left: tuple[str, str, str, str], right: tuple[str, str, str, str]) -> None:
    """Compare strict decisions and count answer sets under relaxed formatting."""
    older, a = read_arm(left)
    newer, b = read_arm(right)
    paired = {k: progress.paired(older[k], newer[k]) for k in older}
    click.echo(json.dumps(dict(strict=paired, left=a, right=b), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
