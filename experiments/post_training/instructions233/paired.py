# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate paired development changes against the release with and without repetition."""

import json
from collections import defaultdict
from pathlib import Path

import click
import numpy as np

from experiments.post_training.instructions233 import client, collect, edits, rank, reminder, screen


def comparison(before: reminder.Panel, after: reminder.Panel) -> dict:
    """Resample pairs within rule, giving each task family half the overall weight."""
    if before.joint.keys() != after.joint.keys():
        raise ValueError("Mismatched development panels")
    groups = defaultdict(list)
    for k, passed in before.joint.items():
        groups[k[:2]].append((int(passed), int(after.joint[k])))
    sizes = defaultdict(int)
    for (task, _), rows in groups.items():
        sizes[task] += len(rows)
    rng = np.random.default_rng(23334)
    delta = np.zeros(10000)
    rates = np.zeros(2)
    wins = defaultdict(int)
    losses = defaultdict(int)
    for (task, _), rows in sorted(groups.items()):
        votes = np.asarray(rows)
        scale = 1 / (len(sizes) * sizes[task])
        rates += votes.sum(axis=0) * scale
        diff = votes[:, 1] - votes[:, 0]
        wins[task] += int(np.sum(diff == 1))
        losses[task] += int(np.sum(diff == -1))
        delta += rng.choice(diff, (len(delta), len(diff))).sum(axis=1) * scale
    return dict(
        before=rates[0],
        after=rates[1],
        wins=dict(wins),
        losses=dict(losses),
        reduction=(rates[1] - rates[0]) / (1 - rates[0]) if not all(before.joint.values()) else None,
        delta_interval=np.quantile(delta, [0.025, 0.975]).tolist(),
        generated_ratio=after.generated / before.generated,
        total_token_ratio=(after.context + after.generated) / (before.context + before.generated),
    )


def panels(model: str, endpoint: str, path: Path) -> dict[str, reminder.Panel]:
    """Read all three original logs and verify bindings before grading the chosen conditions."""
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    trials = screen.panel(40)
    changes = edits.panel(16)
    orders = [t for t in trials if t.prompt == screen.Prompt.DECIDE]
    files = [e for e in changes if e.prompt == screen.Prompt.DECIDE]
    original = rank.answers([t.task for t in trials], path, binding, endpoint)
    original.update(
        rank.answers([e.task for e in changes], path.with_name(path.stem + "-edits.jsonl"), binding, endpoint)
    )
    repeated = rank.answers(
        reminder.requests(orders, files), path.with_name(path.stem + "-reminder.jsonl"), binding, endpoint
    )
    return {
        "decide": reminder.score(None, orders, files, original),
        "repeat": reminder.score(reminder.Strategy.REPEAT, orders, files, repeated),
    }


@click.command()
@click.option("--baseline", type=(str, click.Path(path_type=Path, exists=True)), required=True)
@click.option("--candidate", type=(click.Choice(collect.CHECKPOINTS), str, click.Path(path_type=Path, exists=True)))
def main(baseline: tuple[str, Path], candidate: tuple[str, str, Path] | None):
    release = panels("snowball", *baseline)
    result = {"release_prompt_effect": comparison(release["decide"], release["repeat"])}
    if candidate:
        trained = panels(*candidate)
        for strategy, reference in release.items():
            result[strategy] = comparison(reference, trained[strategy])
    click.echo(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
