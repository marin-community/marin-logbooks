# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnose how assistant history changes prompt growth and desk scores."""

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

from experiments.post_training.festival.browser import ATOMIC_DIGEST, desk_catalog

from .desk_after import HELD, TRAIN, identifiers
from .desk_matched import compare, verify
from .desk_sample import History


def first_action(row: dict) -> tuple:
    return tuple((c["function"]["name"], c["function"]["arguments"]) for c in row["turns"][0]["calls"])


def describe(rows: list[dict]) -> None:
    growth = []
    for row in rows:
        if len(row["turns"]) > 1:
            first, second = (turn["usage"] for turn in row["turns"][:2])
            growth.append(second["prompt_tokens"] - first["prompt_tokens"] - first["completion_tokens"])
    print(
        "passed",
        sum(r["reward"] for r in rows),
        "of",
        len(rows),
        "continuations",
        len(growth),
        "median growth",
        median(growth),
        "negative growth",
        sum(g < 0 for g in growth),
        "stops",
        Counter(r["stop"] for r in rows),
    )


async def diagnose(root: Path) -> None:
    folder = root / "desk-rl"
    tasks = desk_catalog(root / "desk-fresh-atomic-v1.parquet", ATOMIC_DIGEST)
    families = json.loads((folder / "operations.json").read_text())
    splits = {"train": identifiers(folder / "train.parquet", TRAIN), "held": identifiers(folder / "held.parquet", HELD)}
    assert splits["train"].isdisjoint(splits["held"]) and splits["train"] | splits["held"] == set(tasks)
    assert {families[k] for k in splits["held"]}.isdisjoint({families[k] for k in splits["train"]})
    training = [json.loads(line) for line in (folder / "training-calls.jsonl").read_text().splitlines()]
    assert {r["id"] for r in training} == splits["train"]
    results = {}
    for label, step in (("release", 1), ("step8", 8)):
        batch = [row for row in training if row["step"] == step]
        subset = {row["id"] for row in batch}
        assert len(batch) == 128 and len(subset) == 32
        print(label, "training step", step)
        describe(batch)
        panels = {}
        for name in ("matched", "history"):
            report = json.loads((folder / name / f"{label}.json").read_text())
            if name == "history":
                assert report["history"] == History.INTERLEAVED
            else:
                assert "history" not in report
            results[label, name] = await verify(tasks, folder / name, label)
            panels[name] = [r["result"] for r in report["rows"]]
            print(name, "same 32 tasks")
            describe([r for r in panels[name] if r["id"] in subset])
            print(name, "all tasks")
            describe(panels[name])
        pairs = list(zip(panels["matched"], panels["history"], strict=True))
        assert all(a["turns"][0]["usage"]["prompt_tokens"] == b["turns"][0]["usage"]["prompt_tokens"] for a, b in pairs)
        same = [(a, b) for a, b in pairs if first_action(a) == first_action(b) and first_action(a)]
        print("same first tool calls", len(same), "of", len(pairs))
        print("passes when first calls matched", sum(a["reward"] for a, b in same), sum(b["reward"] for a, b in same))
        for split, keys in splits.items():
            print(label, split, "effect of history")
            compare(sorted(keys), families, results[label, "matched"], results[label, "history"])
    for split, keys in splits.items():
        print(split, "effect of training with history")
        compare(sorted(keys), families, results["release", "history"], results["step8", "history"])


if __name__ == "__main__":
    asyncio.run(diagnose(Path(sys.argv[1])))
