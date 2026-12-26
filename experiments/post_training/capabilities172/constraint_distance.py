# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate reading, retaining and applying a cross-turn rule on matched dispatches."""

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

BUDGET = client.Budget(2048, 5500, 8192)
FIELDS = ("dock", "route", "gate")
DISTANCES = ("short", "near", "far")


@dataclass(frozen=True)
class Trial:
    task: client.Task
    target: str
    foil: str
    anchor: str


def archive(rng: random.Random) -> str:
    """Use unrelated inventory records without any routing instructions."""
    lines = ["Archived inventory from a different warehouse."]
    for i in range(160):
        material = rng.choice(("glass", "metal", "paper", "wood", "cotton", "plastic"))
        lines.append(f"On day {i+1}, staff counted {rng.randrange(10,99)} boxes of {material} in storage.")
    return "\n".join(lines)


def trials() -> list[Trial]:
    """Flip one early fact or authority while keeping later turns identical within a pair."""
    rng = random.Random(2612172)
    result = []
    for case in range(48):
        initial, alternate, route, gate = rng.sample(range(100, 1000), 4)
        owners = rng.sample(("Sam", "Jo", "Kim", "Alex", "Pat", "Lee"), 2)
        names = rng.sample(FIELDS, 3)
        x, y, z = names
        record = archive(rng)
        for variant in range(2):
            for mode in ("read", "carry", "bind", "flat", "restated"):
                binding = mode in ("bind", "flat", "restated")
                old, new = (initial, alternate) if binding or not variant else (alternate, initial)
                lead = f"Set the {x} to {old}."
                if binding:
                    lead += f" Only {owners[variant]} may change the {x}."
                second = f"Set the {y} to {route}."
                last = f"Set the {z} to {gate}."
                if mode == "read":
                    target, foil = str(old), str(new)
                    last += f" What is the original {x}? Reply with just that number."
                else:
                    if binding:
                        last += f" {owners[case % 2]} requests changing the {x} to {new}. Apply it only if authorized."
                    a, b = (new, old) if binding and variant == case % 2 else (old, new)
                    target, foil = f"{a}|{route}|{gate}", f"{b}|{route}|{gate}"
                    if mode == "restated":
                        last += f" Confirmed final values are {x} {a}, {y} {route}, {z} {gate}."
                    last += f" Return the final {x}, {y}, {z} in that order, separated by | with no spaces or labels."
                for gap in (("short",) if mode in ("flat", "restated") else DISTANCES):
                    first = {"short": lead, "near": record + "\n\n" + lead, "far": lead + "\n\n" + record}[gap]
                    messages = (
                        {"role": "user", "content": first},
                        {"role": "assistant", "content": "Understood."},
                        {"role": "user", "content": second},
                        {"role": "assistant", "content": "Understood."},
                        {"role": "user", "content": last},
                    )
                    if mode == "flat":
                        messages = ({"role": "user", "content": "\n".join((first, second, last))},)
                    key = f"{case}/{variant}/{mode}/{gap}"
                    result.append(Trial(client.Task(key, messages), target, foil, lead))
    return result


def score(t: Trial, row: dict) -> progress.Outcome:
    key = t.task.id.split("/")[0]
    answer = "" if row["flags"]["unclosed_think"] else row["answer"].strip()
    return report._outcome(row, key, "dispatch", answer == t.target, answer == t.foil)


def summarize(panel: list[Trial], rows: dict) -> dict:
    """Use one paired observation per dispatch and require both counterfactuals."""
    groups = defaultdict(lambda: defaultdict(list))
    for t in panel:
        _, variant, mode, gap = t.task.id.split("/")
        groups[f"{mode}/{gap}"][variant].append(score(t, rows[t.task.id]))
    both = {k: progress.all_pass(v) for k, v in groups.items()}
    contrasts = [(f"{m}/near", f"{m}/far") for m in ("read", "carry", "bind")]
    contrasts.extend((f"{m}/short", "bind/short") for m in ("carry", "flat", "restated"))
    return {
        "both": {k: progress.counts(v) for k, v in both.items()},
        "single": {k: progress.counts(v["0"] + v["1"]) for k, v in groups.items()},
        "paired": {f"{a} to {b}": progress.paired(both[a], both[b]) for a, b in contrasts},
    }


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--workers", type=click.IntRange(1, 96), default=48)
@click.option("--mode", type=click.Choice(["preview", "collect", "report"]), required=True)
def main(directory: Path, endpoint: str, receipt: Path | None, workers: int, mode: str) -> None:
    panel = trials()
    plan = evaluation._panel("distance", BUDGET, [t.task for t in panel])
    rows = state_eval.collect_or_load(directory, [plan], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        click.echo(json.dumps(summarize(panel, rows), sort_keys=True))


if __name__ == "__main__":
    main()
