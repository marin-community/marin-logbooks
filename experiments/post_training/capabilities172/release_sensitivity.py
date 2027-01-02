# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure Figure 2 task contributions and hypothetical changes to the two screened scores."""

import json
import math
from pathlib import Path

import click
import numpy as np

from . import release_rank
from .release_rank import Cell, Tournament, campaign

SCREEN = ("math500", "gsm8k-0shot")


def task_ranks(models: list[list[Cell]], index: int) -> np.ndarray:
    """Count higher scores and half ties in the release slot on each campaign draw."""
    scores = np.array([[cell.score for cell in model] for model in models])
    errors = np.array([[cell.adjusted_sem for cell in model] for model in models])
    rng = np.random.default_rng(campaign.SEED)
    result = np.empty((campaign.DRAWS, scores.shape[1]), dtype=np.float32)
    for start in range(0, campaign.DRAWS, 2000):
        batch = result[start : start + 2000]
        draws = rng.normal(scores, errors, size=(len(batch), *scores.shape)).clip(0, 1)
        selected = draws[:, index : index + 1, :]
        higher = np.count_nonzero(draws > selected, axis=1)
        tied_peers = np.count_nonzero(draws == selected, axis=1) - 1
        batch[:] = 1 + higher + tied_peers / 2
    return result


def binary_cell(score: float, count: int) -> Cell:
    sem = math.sqrt(score * (1 - score) / (count - 1))
    return Cell(score, sem / math.sqrt(campaign.SURVIVAL))


def profile(data: Tournament, counts: dict[str, int]) -> dict:
    """Keep all peer scores and unperturbed cells fixed, using the original campaign for every mean."""
    models = list(data.cells.values())
    index = list(data.cells).index(data.release)
    baseline = release_rank.rank_draws(models, data.log_flops)
    if dict(zip(data.cells, baseline.mean(axis=0).tolist(), strict=True)) != data.expected:
        raise ValueError("Published rank mismatch")
    by_task = task_ranks(models, index)
    if not np.array_equal(by_task.mean(axis=1), baseline[:, index]):
        raise ValueError("Task decomposition disagrees with campaign draws")
    means = dict(zip(data.tasks, by_task.mean(axis=0, dtype=np.float64).tolist(), strict=True))
    original = models[index]
    for task in SCREEN:
        cell = original[data.tasks.index(task)]
        if cell != binary_cell(cell.score, counts[task]):
            raise ValueError("Unmatched release uncertainty")
    changes = {}
    for tasks in (SCREEN[:1], SCREEN[1:], SCREEN):
        estimates = {}
        for label, delta in (("minus_5pp", -0.05), ("minus_1pp", -0.01), ("perfect", 1.0)):
            adjusted = original.copy()
            for task in tasks:
                i = data.tasks.index(task)
                adjusted[i] = binary_cell(min(1.0, original[i].score + delta), counts[task])
            scenario = models.copy()
            scenario[index] = adjusted
            estimates[label] = release_rank.ranks(scenario, data.log_flops)[index]
        changes["+".join(tasks)] = estimates
    return dict(target=data.expected[data.release], task_ranks=means, scenarios=changes)


@click.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True, file_okay=False))
def main(directory: Path):
    data = release_rank.tournament(directory)
    counts = {
        row["benchmark"]: int(row["trial_count"])
        for row in release_rank.rows(directory / "baseline_cell_statistics.csv")
        if row["model"] == data.release
        and row["benchmark"] in SCREEN
        and row["sem_basis"] == "binary_score_from_record_coverage"
    }
    click.echo(json.dumps(profile(data, counts), allow_nan=False))


if __name__ == "__main__":
    main()
