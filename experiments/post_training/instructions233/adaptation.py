# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure how the M1-d merge changes the response to Records training."""

import json
from pathlib import Path

import click
import numpy as np

from experiments.post_training.instructions233 import client, collect, followups, general, iheval, rank

RELEASE_PAIRS = ("parent", "coldparent", "snowball", "coldmerge")
RESAMPLES = 10_000
BOOTSTRAP_SEED = 23376


def effects(outcomes: dict[str, dict[str, float]]) -> dict:
    """Keep all four observations on each source task together in every bootstrap draw."""
    keys = outcomes["parent"].keys()
    if not keys or any(outcomes[name].keys() != keys for name in RELEASE_PAIRS):
        raise ValueError("Mismatched tasks in release comparison")
    values = np.array([[outcomes[name][key] for key in sorted(keys)] for name in RELEASE_PAIRS], dtype=float)
    parent, trained_parent, merge, trained_merge = values
    parent_gain = trained_parent - parent
    merge_gain = trained_merge - merge
    results = {}
    for label, delta in (
        ("starting_gap", merge - parent),
        ("parent_gain", parent_gain),
        ("merge_gain", merge_gain),
        ("final_gap", trained_merge - trained_parent),
        ("gain_difference", merge_gain - parent_gain),
    ):
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = rng.choice(delta, (RESAMPLES, len(keys))).mean(axis=1)
        results[label] = dict(estimate=float(delta.mean()), interval=np.quantile(draws, [0.025, 0.975]).tolist())
    return dict(tasks=len(keys), rates=dict(zip(RELEASE_PAIRS, values.mean(axis=1).tolist(), strict=True)), **results)


def score(root: Path, suite: str, logs: dict[str, tuple[str, Path]]) -> dict:
    """Reconstruct the evaluation requests and validate the four cached transcripts."""
    hierarchy = suite == "iheval"
    cases = iheval.panel(root) if hierarchy else general.panel(root)
    tasks = [case.task for case in cases]
    if hierarchy:
        tasks = followups.collection_order(tasks)
    scores = {}
    costs = {}
    for model in RELEASE_PAIRS:
        endpoint, path = logs[model]
        name = collect.MODELS[model]
        rows = rank.answers(tasks, path, client.Binding(name, name.split("@")[1]), endpoint)
        if hierarchy:
            scores[model] = iheval.scores(cases, rows)
        else:
            scores[model] = {
                key: {c.task.id: float(c.correct(rows[c.task.id])) for c in cases if c.suite == key}
                for key in sorted({case.suite for case in cases})
            }
        costs[model] = {
            key: sum(row["usage"][key] for row in rows.values()) for key in ("prompt_tokens", "completion_tokens")
        }
    metrics = {k: effects({m: scores[m][k] for m in RELEASE_PAIRS}) for k in scores["parent"]}
    return dict(metrics=metrics, costs=costs)


LOG = (str, click.Path(path_type=Path, exists=True))


@click.command()
@click.argument("root", type=click.Path(path_type=Path, exists=True))
@click.argument("suite", type=click.Choice(["iheval", "general"]))
@click.option("--parent", type=LOG, required=True)
@click.option("--coldparent", type=LOG, required=True)
@click.option("--snowball", type=LOG, required=True)
@click.option("--coldmerge", type=LOG, required=True)
def main(root: Path, suite: str, **logs: tuple[str, Path]):
    click.echo(json.dumps(score(root, suite, logs), sort_keys=True))


if __name__ == "__main__":
    main()
