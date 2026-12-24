# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure restoration and preservation in manifest updates without a calculation."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import routing_history as history
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

UPDATES = ("count_set_clean", "count_set_archived", "count_card_clean", "count_card_archived")
CONTROLS = ("hold_latest_archived", "full_manifest_control")
PAIRS = (
    ("count_set_clean", "count_set_archived"),
    ("count_card_clean", "count_card_archived"),
    ("count_set_clean", "count_card_clean"),
    ("count_set_archived", "count_card_archived"),
    ("clean", "archived"),
)


def panel(split: history.Split) -> evaluation.Panel:
    """Keep six complete first answers per source manifest in independent histories."""
    tasks = [client.Task(t.identifier, t.messages) for case in history.cases(split) for t in case.tasks.values()]
    return evaluation._panel(f"routing_{split}", evaluation.LONG_BUDGET, tasks)


def measures(split: history.Split, rows: dict) -> tuple[report.Suite, dict[str, Counter]]:
    """Separate finding a referenced quantity from preserving and restoring fields."""
    cases = history.cases(split)
    expected = {case.tasks[key].identifier for case in cases for key in (*UPDATES, *CONTROLS)}
    if rows.keys() != expected:
        raise ValueError("Incomplete or unexpected manifest responses")
    groups = defaultdict(list)
    details = defaultdict(Counter)
    for case in cases:
        for key, task in case.tasks.items():
            row = rows[task.identifier]
            eligible = row["finish_reason"] == "stop" and not row["flags"]["unclosed_think"]
            score = history.score(task, row["answer"] if eligible else "")
            copies = {name: match and not score.complete for name, match in score.foils.items()}
            groups[key].append(report._outcome(row, case.identifier, case.setting, score.complete, any(copies.values())))
            counts = details[key]
            counts.update(copies)
            counts.update(eligible=eligible, parseable=score.parseable, units=score.units, contact=score.contact)
            if key in UPDATES:
                restored, kept = score.destination, score.time_slot
                if case.restored_field == history.RestoredField.TIME_SLOT:
                    restored, kept = kept, restored
                counts.update(
                    restored=restored,
                    kept=kept,
                    both=restored and kept,
                    units_right_history_wrong=score.units and not (restored and kept),
                )
                counts[f"correct_{case.quote_identity.value}"] += score.complete
    for joint, branches in (
        ("clean", UPDATES[::2]),
        ("archived", UPDATES[1::2]),
        ("updates", UPDATES),
        ("controls", CONTROLS),
        ("all", (*UPDATES, *CONTROLS)),
    ):
        groups[joint] = progress.all_pass({key: groups[key] for key in branches})
    return dict(groups), dict(details)


def summarize(split: history.Split, rows: dict) -> dict:
    groups, details = measures(split, rows)
    return {
        "scores": progress.describe_groups(groups),
        "details": details,
        "changes": {f"{left}_to_{right}": progress.paired(groups[left], groups[right]) for left, right in PAIRS},
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--split", type=click.Choice(("dev", "reserved")), required=True)
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
def main(directory: Path, split: history.Split, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    """Score a complete set of first replies from a single model."""
    plan = panel(split)
    rows = state_eval.collect_or_load(directory, [plan], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        result = summarize(split, rows)
        (directory / f"{plan.name}.json").write_text(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
