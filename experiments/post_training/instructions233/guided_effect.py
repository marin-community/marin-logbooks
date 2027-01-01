# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare matched Guided learning curves after checking each run with probe_report."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np
from finestore.rl.run_records import read_evaluations
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.instructions233 import collect, curve, paired, probe_report, reminder

STEPS = (0, 25, 50, 75)
RESAMPLES = 10_000
SEED = 23378


@dataclass(frozen=True)
class Measurements:
    digests: dict[tuple[int, str], str]
    main: list[reminder.Panel]
    aligned: list[reminder.Panel]


def measure(path: Path, start: str) -> Measurements:
    """Validate the matching seed, starting model and full 448-task panel at each step."""
    receipt = json.loads(path.read_text())
    config = receipt["config"]
    model = config["inputs"]["model"]
    if (
        receipt["result"]["state"] != "succeeded"
        or config["run"]["seed"] != 20261020
        or config["skyrl"]["trainer"]["seed"] != 20261020
    ):
        raise ValueError("Expected a successful Guided run at the primary seed")
    if (
        f'{model["tokenizer_uri"]}@{model["tokenizer_revision"]}' != collect.MODELS[start]
        or model["tokenizer_revision"] not in model["identity"]
    ):
        raise ValueError("Wrong release")
    root = config["artifacts"]["export_root"]
    rows = read_evaluations(root, attempt_id=receipt["result"]["attempt_id"])
    digests = {(r.step, r.task_id): r.task_digest for r in rows if r.task_digest}
    if len(digests) != len(rows) or len(rows) != 448 * len(STEPS):
        raise ValueError("Missing or duplicated evaluation results")
    main = [r for r in rows if not r.task_id.startswith("shell/aligned/")]
    aligned = [r for r in rows if r.task_id.startswith("shell/aligned/")]
    cases = curve.with_actions()
    controls = curve.aligned()
    return Measurements(
        digests,
        [probe_report.panel(main, step, cases) for step in STEPS],
        [probe_report.panel(aligned, step, controls) for step in STEPS],
    )


def contrasts(before: list[reminder.Panel], after: list[reminder.Panel]) -> dict:
    """Resample by rule, keeping text and shell versions of a delivery together."""
    panels = (before[0], before[-1], after[0], after[-1])
    keys = panels[0].joint.keys()
    if not keys or any(p.joint.keys() != keys for p in panels):
        raise ValueError("Mismatched Guided pairs")
    sizes = Counter(k[0] for k in keys)
    groups = defaultdict(lambda: defaultdict(list))
    for key in sorted(keys):
        source, rule, index = key
        family = "delivery" if source == "shell" and "delivery" in sizes else source
        weight = 1 / (len(sizes) * sizes[source])
        groups[family, rule][index].append(np.array([int(p.joint[key]) for p in panels]) * weight)
    totals = np.zeros((RESAMPLES, len(panels)))
    point = np.zeros(len(panels))
    rng = np.random.default_rng(SEED)
    for (family, _), block in sorted(groups.items()):
        expected = 2 if family == "delivery" and "shell" in sizes else 1
        if any(len(rows) != expected for rows in block.values()):
            raise ValueError("Incomplete matched delivery")
        values = np.array([np.sum(rows, axis=0) for rows in block.values()])
        point += values.sum(axis=0)
        totals += rng.choice(values, (RESAMPLES, len(values)), axis=0).sum(axis=1)
    result = {}
    for label, coefficients in (
        ("parent_gain", [-1, 1, 0, 0]),
        ("merge_gain", [0, 0, -1, 1]),
        ("gain_difference", [1, -1, -1, 1]),
        ("final_gap", [0, -1, 0, 1]),
    ):
        result[label] = dict(
            estimate=float(point @ coefficients), interval=np.quantile(totals @ coefficients, [0.025, 0.975]).tolist()
        )
    return result


def trajectory(run: Measurements) -> list[dict]:
    """Report the primary mean and token use across all probes."""
    return [
        dict(
            step=i,
            mean=paired.comparison(run.main[0], panel)["after"],
            aligned=sum(control.joint.values()),
            generated=panel.generated + control.generated,
        )
        for i, panel, control in zip(STEPS, run.main, run.aligned, strict=True)
    ]


@click.command()
@click.argument("parent", type=click.Path(path_type=Path, exists=True))
@click.argument("merge", type=click.Path(path_type=Path, exists=True))
def main(parent: Path, merge: Path):
    """Read the two local terminal manifests and load their native evaluation records."""
    configure_coreweave_s3()
    a, b = measure(parent, "parent"), measure(merge, "snowball")
    if a.digests != b.digests:
        raise ValueError("Evaluation tasks changed across releases")
    click.echo(
        json.dumps(
            dict(
                parent=trajectory(a),
                merge=trajectory(b),
                primary=contrasts(a.main, b.main),
                aligned=contrasts(a.aligned, b.aligned),
            )
        )
    )


if __name__ == "__main__":
    main()
