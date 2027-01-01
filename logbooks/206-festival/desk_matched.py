# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay both private panels and compare the same operation families under matched sampling."""

import asyncio
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import comb
from pathlib import Path
from statistics import mean

from taskcompendium.models import TaskSpec

from experiments.post_training.festival.browser import ATOMIC_DIGEST, desk_catalog
from experiments.post_training.mismatch_probe.metrics import prompt_cluster_bootstrap
from experiments.post_training.office.desk_eval import COMPLETION, CONTEXT, episode
from experiments.post_training.office.desk_replay import replay

from .desk_after import HELD, TRAIN, identifiers
from .desk_sample import CHECKPOINTS, DRAWS, OPTIONS, seed_for


@dataclass(frozen=True)
class Outcome:
    passes: int
    pass_four: float
    tokens: float
    length: int
    turn_limit: int


async def verify(tasks: dict[str, TaskSpec], folder: Path, label: str) -> dict[str, Outcome]:
    report = json.loads((folder / f"{label}.json").read_text())
    assert report["fingerprint"] == CHECKPOINTS[label] and report["archive"] == ATOMIC_DIGEST
    assert report["sampling"] == OPTIONS and report["context"] == CONTEXT and report["completion"] == COMPLETION
    assert report["limits"] == episode(next(iter(tasks.values()))).limits.model_dump(mode="json")
    expected = ((key, draw) for draw in range(DRAWS) for key in tasks)
    grouped = defaultdict(list)
    for (key, draw), record in zip(expected, report["rows"], strict=True):
        assert record["draw"] == draw and record["seed"] == seed_for(key, draw)
        row = record["result"]
        assert row["id"] == key and row["reward"] in (0, 1)
        assert await replay(tasks[key], row) == row
        grouped[key].append(row)

    outcomes = {}
    for key, rows in grouped.items():
        passes = sum(int(row["reward"]) for row in rows)
        stops = Counter(row["stop"] for row in rows)
        tokens = sum(turn["usage"]["completion_tokens"] for row in rows for turn in row["turns"])
        outcomes[key] = Outcome(
            passes, 1 - comb(DRAWS - passes, 4) / comb(DRAWS, 4), tokens / DRAWS, stops["length"], stops["max_turns"]
        )
    return outcomes


def compare(keys: list[str], families: dict[str, str], release: dict[str, Outcome], step8: dict[str, Outcome]) -> None:
    changes = defaultdict(int)
    for key in keys:
        changes[families[key]] += step8[key].passes - release[key].passes
    assert set(Counter(families[key] for key in keys).values()) == {2}
    for label, outcomes in (("release", release), ("step8", step8)):
        rows = [outcomes[k] for k in keys]
        print(
            label,
            "passes",
            sum(r.passes for r in rows),
            "/",
            len(rows) * DRAWS,
            "pass@4",
            mean(r.pass_four for r in rows),
            "mean_tokens",
            mean(r.tokens for r in rows),
            "length",
            sum(r.length for r in rows),
            "turn_limit",
            sum(r.turn_limit for r in rows),
            "tasks_solved_once_or_more",
            sum(r.passes > 0 for r in rows),
        )

    def difference(indices: list[int]) -> dict[str, float | int]:
        pairs = [(release[keys[i]], step8[keys[i]]) for i in indices]
        return {
            "pass@1": sum(b.passes - a.passes for a, b in pairs) / (len(indices) * DRAWS),
            "pass@4": sum(b.pass_four - a.pass_four for a, b in pairs) / len(indices),
        }

    estimates = prompt_cluster_bootstrap([families[k] for k in keys], difference, seed=206, draws=20000)
    print("paired change", estimates.point, "95% family bootstrap", estimates.intervals)
    print("family changes", Counter((value > 0) - (value < 0) for value in changes.values()))


async def main(root: Path, folder: Path) -> None:
    tasks = desk_catalog(root / "desk-fresh-atomic-v1.parquet", ATOMIC_DIGEST)
    directory = root / "desk-rl"
    train = identifiers(directory / "train.parquet", TRAIN)
    held = identifiers(directory / "held.parquet", HELD)
    families = json.loads((directory / "operations.json").read_text())
    assert set(families) == set(tasks) == train | held and train.isdisjoint(held)
    assert {families[k] for k in train}.isdisjoint({families[k] for k in held})
    release = await verify(tasks, folder, "release")
    step8 = await verify(tasks, folder, "step8")
    for split, ids in (("held", held), ("train", train)):
        print(split)
        compare(sorted(ids), families, release, step8)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2])))
