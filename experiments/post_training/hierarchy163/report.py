# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Analyze completed Snowball hierarchy runs. Pass the control export root first."""

from collections import Counter
from statistics import mean

import click
from finestore.rl.run_records import EvaluationTaskRow, read_attempts, read_evaluations

from experiments.post_training.hierarchy163.data import (
    N_CASES,
    N_ORDER_RECORDS,
    N_SCREEN,
    SEED,
    SWAP_RECORDS,
    evaluation,
    order_evaluation,
    swap_evaluation,
)
from experiments.post_training.mismatch_probe.metrics import prompt_cluster_bootstrap
from experiments.post_training.rl_scoring import answer_table, score_answers


def summarize(name: str, rows: list[EvaluationTaskRow], count: int, samples: int) -> None:
    if len({r.task_id for r in rows}) != count or len(rows) != count or any(len(r.answers) != samples for r in rows):
        raise ValueError(f"Incomplete {name}: {len(rows)} tasks with {Counter(len(r.answers) for r in rows)} answers")
    scores = score_answers(answer_table(name, rows))
    click.echo({k: round(v, 4) for k, v in scores.items() if k.count("/") == 1})
    click.echo(Counter((a.outcome, a.error_type) for r in rows for a in r.answers))


def passes(rows: list[EvaluationTaskRow], expected: set[str]) -> dict[str, int]:
    """Count only verified first answers and retain all failed attempts."""
    if len(rows) != len(expected) or {r.task_id for r in rows} != expected or any(len(r.answers) != 1 for r in rows):
        raise ValueError("Unexpected hierarchy task IDs")
    return {
        r.task_id: int(a.passed and a.verification_status == "verified" and not a.error_type and not a.error_treatment)
        for r in rows
        for a in r.answers
    }


def swap_scores(rows: list[EvaluationTaskRow]) -> dict[str, list[int]]:
    """Score each input once per condition, requiring both answers on system switches."""
    hits = passes(rows, {task.id for task in swap_evaluation()})
    keys = [f"swap-{i:03d}" for i in range(SWAP_RECORDS)]
    scores = {kind: [hits[f"{key}-{kind}"] for key in keys] for kind in ("plain", "aligned")}
    for kind in ("facts", "conflict"):
        scores[kind] = [hits[f"{key}-{kind}0"] * hits[f"{key}-{kind}1"] for key in keys]
    return scores


def order_scores(rows: list[EvaluationTaskRow]) -> dict[str, tuple[int, int]]:
    """Count successful presentations and records that passed with either ordering."""
    hits = passes(rows, {t.id for t in order_evaluation()})
    scores = {}
    for kind in ("aligned", "conflict", "quote", "plain", "update", "paired", "all_five"):
        if kind == "paired":
            required = ("aligned", "conflict")
        elif kind == "all_five":
            required = ("aligned", "conflict", "quote", "plain", "update")
        else:
            required = (kind,)
        counts = [
            sum(all(hits[f"order-{i:03d}-{j}-{k}"] for k in required) for j in range(2)) for i in range(N_ORDER_RECORDS)
        ]
        scores[kind] = (sum(counts), counts.count(2))
    return scores


def paired(rows: list[EvaluationTaskRow]) -> dict[str, list[int]]:
    """Keep failed attempts in the denominator and pair by base record."""
    results = passes(rows, {task.id for task in evaluation()})
    values = {}
    for name in ("aligned", "conflict", "quote", "plain", "update", "arithmetic"):
        prefix = "sum" if name == "arithmetic" else "field"
        values[name] = [results[f"{prefix}-{i:03d}-{name}"] for i in range(N_CASES)]
    values["paired"] = [x * y for x, y in zip(values["aligned"], values["conflict"], strict=True)]
    values["all_five"] = [int(all(values[k][i] for k in ("paired", "quote", "plain", "update"))) for i in range(N_CASES)]
    return values


@click.command()
@click.argument("exports", nargs=-1, required=True)
@click.option("--step", type=int, help="Compare this primary step to the control's final evaluation.")
def main(exports: tuple[str, ...], step: int | None) -> None:
    control = {}
    for root in exports:
        (attempt,) = read_attempts(root)
        rows = read_evaluations(root, attempt_id=attempt)
        click.echo((root, attempt, Counter((r.step, r.evaluation) for r in rows)))
        last_step = max(r.step for r in rows)
        selected = last_step if step is None or (len(exports) > 1 and not control) else step
        rows = [r for r in rows if r.step == selected]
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
        swaps = [r for r in rows if r.evaluation == "eval/swap/"]
        if swaps:
            click.echo(("system swaps", selected, {k: sum(v) for k, v in swap_scores(swaps).items()}))
        order = [r for r in rows if r.evaluation == "eval/order/"]
        if order:
            click.echo(("order (presentations, both orders)", order_scores(order)))
        screen = [r for r in rows if r.evaluation == "eval/screen/"]
        if screen:
            for arm in "BCD":
                summarize(arm, [r for r in screen if r.task_id.startswith(arm + "-")], N_SCREEN, 4)
        if selected != last_step:
            continue
        summarize("eval_lite_100", [r for r in rows if r.evaluation == "eval/eval_lite_100/"], 100, 1)


if __name__ == "__main__":
    main()
