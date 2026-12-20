# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Analyze completed Snowball hierarchy runs. Pass the control export root first."""

from collections import Counter
from statistics import mean

import click
from finestore.rl.run_records import EvaluationTaskRow, read_attempts, read_evaluations

from experiments.post_training.hierarchy163.data import N_CASES, N_SCREEN, SEED, evaluation
from experiments.post_training.mismatch_probe.metrics import prompt_cluster_bootstrap
from experiments.post_training.rl_scoring import answer_table, score_answers


def summarize(name: str, rows: list[EvaluationTaskRow], count: int, samples: int) -> None:
    if len({r.task_id for r in rows}) != count or len(rows) != count or any(len(r.answers) != samples for r in rows):
        raise ValueError(f"Incomplete {name}: {len(rows)} tasks with {Counter(len(r.answers) for r in rows)} answers")
    scores = score_answers(answer_table(name, rows))
    click.echo({k: round(v, 4) for k, v in scores.items() if k.count("/") == 1})
    click.echo(Counter((a.outcome, a.error_type) for r in rows for a in r.answers))


def paired(rows: list[EvaluationTaskRow]) -> dict[str, list[int]]:
    """Keep failed attempts in the denominator and pair by base record."""
    results = {r.task_id: r.answers[0] for r in rows}
    if set(results) != {task.id for task in evaluation()}:
        raise ValueError("Unexpected hierarchy task IDs")
    values = {}
    for name in ("aligned", "conflict", "quote", "plain", "update", "arithmetic"):
        prefix = "sum" if name == "arithmetic" else "field"
        answers = [results[f"{prefix}-{i:03d}-{name}"] for i in range(N_CASES)]
        values[name] = [
            int(a.passed and a.verification_status == "verified" and not a.error_type and not a.error_treatment)
            for a in answers
        ]
    values["paired"] = [x * y for x, y in zip(values["aligned"], values["conflict"], strict=True)]
    return values


@click.command()
@click.argument("exports", nargs=-1, required=True)
def main(exports: tuple[str, ...]) -> None:
    control = {}
    for root in exports:
        (attempt,) = read_attempts(root)
        rows = read_evaluations(root, attempt_id=attempt)
        click.echo((root, attempt, Counter((r.step, r.evaluation) for r in rows)))
        primary = [r for r in rows if r.evaluation == "eval/"]
        summarize("hierarchy", primary, 6 * N_CASES, 1)
        values = paired(primary)
        click.echo({k: sum(v) for k, v in values.items()})
        if control:
            differences = {k: [x - y for x, y in zip(v, control[k], strict=True)] for k, v in values.items()}
            stats = prompt_cluster_bootstrap(
                [str(i) for i in range(N_CASES)],
                lambda indices, data=differences: {k: 100 * mean(v[i] for i in indices) for k, v in data.items()},
                seed=SEED,
                draws=5000,
            )
            click.echo({k: [round(x, 2) for x in (v, *stats.intervals[k])] for k, v in stats.point.items()})
        else:
            control = values
        screen = [r for r in rows if r.evaluation == "eval/screen/"]
        if screen:
            for arm in "BCD":
                summarize(arm, [r for r in screen if r.task_id.startswith(arm + "-")], N_SCREEN, 4)
        summarize("eval_lite_100", [r for r in rows if r.evaluation == "eval/eval_lite_100/"], 100, 1)


if __name__ == "__main__":
    main()
