# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure preservation on the original four-turn travel histories from #172."""

import asyncio
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import click

from experiments.post_training.instructions233 import client, collect, rank

PANEL_DIGEST = "8db6ba0a7b8b3706c9d26a3c8c14bac4d4471466fb20babdd5af284cafee05b8"


@click.command()
@click.argument("model", type=click.Choice(list(collect.MODELS)))
@click.argument("endpoint")
@click.argument("path", type=click.Path(path_type=Path))
@click.option("--panel", type=click.Path(path_type=Path, exists=True), required=True)
@click.option("--mode", type=click.Choice(["collect", "report"]), required=True)
def main(model: str, endpoint: str, path: Path, panel: Path, mode: str):
    data = panel.read_bytes()
    if hashlib.sha256(data).hexdigest() != PANEL_DIGEST:
        raise ValueError("Expected the archived four-turn panel at 850653e0")
    cases = [json.loads(line) for line in data.splitlines()]
    tasks = [client.Task(t["id"], tuple(t["messages"])) for t in cases]
    random.Random(23341).shuffle(tasks)
    binding = client.Binding(collect.MODELS[model], collect.MODELS[model].split("@")[1])
    if mode == "collect":
        asyncio.run(collect.collect(tasks, binding, endpoint, path, 48))
    rows = rank.answers(tasks, path, binding, endpoint)
    joint = Counter()
    pivot = Counter()
    retained = Counter()
    tokens = 0
    for case in cases:
        row = rows[case["id"]]
        tokens += row["usage"]["completion_tokens"]
        trip, _, load, *_ = case["id"].split("/")
        key = (trip, load)
        expected = case["target"].split(",")
        foil = case["foil"].split(",")
        (index,) = [i for i, (a, b) in enumerate(zip(expected, foil, strict=True)) if a != b]
        values = [s.strip() for s in row["answer"].split(",")]
        if len(values) != 16 or row["finish_reason"] != "stop" or row["flags"]["unclosed_think"]:
            continue
        joint[key] += int(values == expected)
        pivot[key] += int(values[index] == expected[index])
        retained[key] += int(all(v == expected[i] for i, v in enumerate(values) if i != index))
    for counts in (joint, pivot, retained):
        click.echo(dict(Counter(load for (_, load), n in counts.items() if n == 2)))
    click.echo(dict(tokens=tokens, pairs=sum(n == 2 for n in joint.values())))


if __name__ == "__main__":
    main()
