# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare matched learning curves after checking each run with probe_report."""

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


def measure(path: Path, start: str, mix: str, seed: int) -> Measurements:
    """Validate the matching seed, starting model and full 448-task panel at each step."""
    receipt = json.loads(path.read_text())
    config = receipt["config"]
    model = config["inputs"]["model"]
    if (
        receipt["result"]["state"] != "succeeded"
        or config["run"]["seed"] != seed
        or config["skyrl"]["trainer"]["seed"] != seed
    ):
        raise ValueError(f"Expected a successful run with seed {seed}")
    for name in ("train_data", "validation_data"):
        (source,) = config["inputs"][name]
        if source["identity"].split("@")[0] != f"datasets/ih233/{mix}":
            raise ValueError(f"Expected {mix} for {name}")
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


def contrasts(before: list[reminder.Panel], after: list[reminder.Panel], names: tuple[str, str]) -> dict:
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
        (f"{names[0]}_gain", [-1, 1, 0, 0]),
        (f"{names[1]}_gain", [0, 0, -1, 1]),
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
@click.argument("baseline", type=click.Path(path_type=Path, exists=True))
@click.argument("candidate", type=click.Path(path_type=Path, exists=True))
@click.option("--seed", type=click.IntRange(20261020, 20261022), required=True)
@click.option("--editions", is_flag=True)
def main(baseline: Path, candidate: Path, seed: int, editions: bool):
    """Compare parent and merge on Guided, or Guided and Editions on v0.25 at the given seed."""
    configure_coreweave_s3()
    if not editions:
        names = ("parent", "merge")
        a = measure(baseline, "parent", "guided", seed)
        b = measure(candidate, "snowball", "guided", seed)
    else:
        names = ("guided", "editions")
        a = measure(baseline, "snowball", "guided", seed)
        b = measure(candidate, "snowball", "editions", seed)
    if a.digests != b.digests:
        raise ValueError("Evaluation tasks changed between runs")
    result = {
        names[0]: trajectory(a),
        names[1]: trajectory(b),
        "primary": contrasts(a.main, b.main, names),
        "aligned": contrasts(a.aligned, b.aligned, names),
    }
    click.echo(json.dumps(result))


if __name__ == "__main__":
    main()
