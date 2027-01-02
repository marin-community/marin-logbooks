# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare Guided gains across releases on the same problems and training seeds."""

import json
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.instructions233 import guided_effect, reminder


@dataclass(frozen=True)
class Comparison:
    parent_start: reminder.Panel
    parent_end: reminder.Panel
    merge_start: reminder.Panel
    merge_end: reminder.Panel


def family_gains(runs: list[Comparison]) -> dict:
    """Pair the four observations before averaging seeds, then resample problems within each rule."""
    keys = runs[0].parent_start.joint.keys()
    panels = [(r.parent_start, r.parent_end, r.merge_start, r.merge_end) for r in runs]
    if not keys or any(p.joint.keys() != keys for run in panels for p in run):
        raise ValueError("Mismatched Guided problems across releases or seeds")
    result = {}
    for family in sorted({k[0] for k in keys}):
        rng = np.random.default_rng(guided_effect.SEED)
        boot = np.zeros(guided_effect.RESAMPLES)
        rules = {}
        total = np.zeros((len(runs), 4))
        count = 0
        for rule in sorted({k[1] for k in keys if k[0] == family}):
            group = sorted(k for k in keys if k[:2] == (family, rule))
            values = np.array([[[int(p.joint[k]) for p in run] for run in panels] for k in group])
            counts = values.sum(axis=0)
            total += counts
            count += len(group)
            rules[rule] = dict(problems=len(group), passes=counts.sum(axis=0).tolist())
            delta = (values @ [1, -1, -1, 1]).mean(axis=1)
            boot += rng.choice(delta, (len(boot), len(group))).sum(axis=1)
        differences = total @ [1, -1, -1, 1] / count
        result[family] = dict(
            problems=count,
            rates=(total.mean(axis=0) / count).tolist(),
            differences=differences.tolist(),
            mean=float(differences.mean()),
            task_interval=np.quantile(boot / count, [0.025, 0.975]).tolist(),
            rules=rules,
        )
    return result


@click.command()
@click.option("--pair", type=(int, Path, Path), multiple=True, required=True, help="Seed and two terminal receipts.")
def main(pair: tuple[tuple[int, Path, Path], ...]):
    """Supply each seed once. Counts and rates give v0.2 start/end followed by v0.25 start/end."""
    if len({seed for seed, _, _ in pair}) != len(pair):
        raise click.UsageError("Duplicate training seed")
    configure_coreweave_s3()
    runs = []
    digests = None
    for seed, parent, merge in pair:
        a = guided_effect.measure(parent, "parent", "guided", seed)
        b = guided_effect.measure(merge, "snowball", "guided", seed)
        if digests is None:
            digests = a.digests
        if a.digests != digests or b.digests != digests:
            raise ValueError("Guided prompts changed between runs")
        runs.append(Comparison(a.main[0], a.main[-1], b.main[0], b.main[-1]))
    click.echo(json.dumps(family_gains(runs)))


if __name__ == "__main__":
    main()
