# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay Snowball Figure 2 and score a replacement in the same tournament slot."""

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import click
import numpy as np

# The original campaign's directory contains hyphens.
campaign = import_module(
    "experiments.evaluation.campaigns.eval-campaign-09-25-unlabeled.analysis.critical_difference.plot"
)

# Public data from penfever/b7deea3a2eaec1642a56c0d67ba1e41a at 191228e26bc3c2ef1a3c2496a7fd192d10f3c1d8.
DIGESTS = {
    "baseline_cell_statistics.csv": "c514bfa1914c3ea05b6b4addcb965b6879c859881035734bb176cae20615e32d",
    "critical_difference_uncontrolled.csv": "f1033b1e36c287e4679e669eb5c117046b48ad5f2e46b8a0e81e8925a3062e8b",
    "model_flops.csv": "02e71e35f77657a8647409c83b7357f176a7a203085e0bcc0d346b66092348ac",
    "snowball_selection.json": "521228c5e6ae14ac809222838cb31823cf6a8f221d188f846baa7c0b09d79629",
}


@dataclass(frozen=True)
class Cell:
    score: float
    adjusted_sem: float


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def panel(data: list[dict[str, str]], benchmarks: list[str]) -> dict[str, list[Cell]]:
    """Validate campaign cell statistics and restore the published benchmark order."""
    cells: dict[str, dict[str, Cell]] = {}
    for row in data:
        model, task = row["model"], row["benchmark"]
        if not model.strip() or task in cells.setdefault(model, {}):
            raise ValueError(f"Missing model or duplicate cell for {model} / {task}")
        score = float(row["score"])
        sem, adjusted = float(row["sem"]), float(row["adjusted_sem"])
        if not 0 <= score <= 1 or not math.isfinite(adjusted) or adjusted < 0:
            raise ValueError(f"Invalid score or uncertainty for {model} / {task}")
        if not math.isclose(adjusted, sem / math.sqrt(campaign.SURVIVAL), rel_tol=1e-12):
            raise ValueError(f"Incorrect SEM adjustment for {model} / {task}")
        if int(row["trial_count"]) < 2 or not row["source"].strip():
            raise ValueError(f"Missing evidence for {model} / {task}")
        cells[model][task] = Cell(score, adjusted)
    for model, tasks in cells.items():
        if difference := set(benchmarks).symmetric_difference(tasks):
            raise ValueError(f"Benchmark mismatch for {model}: {sorted(difference)}")
    return {model: [tasks[name] for name in benchmarks] for model, tasks in cells.items()}


def rank_draws(models: list[list[Cell]], log_flops: np.ndarray) -> np.ndarray:
    """Preserve the campaign's seed, draw layout and float32 reduction order."""
    scores = np.array([[cell.score for cell in model] for model in models])
    errors = np.array([[cell.adjusted_sem for cell in model] for model in models])
    return campaign.sampled_ranks(scores, errors, log_flops, controlled=False)


def ranks(models: list[list[Cell]], log_flops: np.ndarray) -> list[float]:
    return np.mean(rank_draws(models, log_flops), axis=0).tolist()


@dataclass(frozen=True)
class Tournament:
    tasks: list[str]
    release: str
    cells: dict[str, list[Cell]]
    log_flops: np.ndarray
    expected: dict[str, float]


def tournament(directory: Path) -> Tournament:
    """Load the pinned campaign snapshot in its original sampling order."""
    for name, digest in DIGESTS.items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed release input: {name}")
    selection = json.loads((directory / "snowball_selection.json").read_text())
    tasks = selection["benchmarks"]
    release = selection["winner"]
    cells = panel(rows(directory / "baseline_cell_statistics.csv"), tasks)
    flops = {row["model"]: float(row["total_flops"]) for row in rows(directory / "model_flops.csv")}
    expected = {
        row["model"]: float(row["mean_rank"]) for row in rows(directory / "critical_difference_uncontrolled.csv")
    }
    log_flops = np.log10([flops[model] for model in cells])
    return Tournament(tasks, release, cells, log_flops, expected)


def compare(directory: Path, candidate: Path | None) -> dict:
    """Verify all published ranks before reporting a candidate's accuracy statistic."""
    data = tournament(directory)
    tasks, release, cells = data.tasks, data.release, data.cells
    log_flops, expected = data.log_flops, data.expected
    original = dict(zip(cells, ranks(list(cells.values()), log_flops), strict=True))
    if original != expected:
        raise ValueError(f"Published ranks did not reproduce: {original}")
    report = {"benchmark_count": len(tasks), "published_ranks": original, "target": original[release]}
    if candidate is None:
        return report
    replacement = panel(rows(candidate), tasks)
    if len(replacement) != 1 or replacement.keys() & cells.keys():
        raise ValueError("Supply one distinct candidate")
    name, values = next(iter(replacement.items()))
    deltas = [new.score - old.score for new, old in zip(values, cells[release], strict=True)]
    # Assignment to an existing key keeps the release model's draws paired.
    cells[release] = values
    rank = ranks(list(cells.values()), log_flops)[list(cells).index(release)]
    return {
        **report,
        "candidate": name,
        "mean_rank": rank,
        "rank_change": rank - original[release],
        "meets_rank_target": rank <= original[release],
        "score_changes": dict(zip(tasks, deltas, strict=True)),
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True, file_okay=False))
@click.option("--candidate", type=click.Path(path_type=Path, exists=True, dir_okay=False))
def main(directory: Path, candidate: Path | None) -> None:
    """Read the public snapshot and optionally one complete campaign cell CSV."""
    click.echo(json.dumps(compare(directory, candidate), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
