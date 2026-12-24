# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare constructing a whole inventory to answering its seven component questions."""

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from pathlib import Path

import click

from experiments.post_training.capabilities172 import progress, state_eval
from experiments.post_training.capabilities172 import transfer_client as client
from experiments.post_training.capabilities172 import transfer_eval as evaluation
from experiments.post_training.capabilities172 import transfer_report as report

_PARCELS = "ABCDEFG"
_BINS = tuple(range(1, len(_PARCELS) + 1))
_PAIRS = tuple(combinations(_BINS, 2))
_LENGTHS = (6, 14, 26)
_PER_LENGTH = 28


class View(StrEnum):
    WHOLE = "whole"
    MIDPOINT = "midpoint"
    FINAL = "final"


@dataclass(frozen=True)
class Inventory:
    key: str
    initial: str
    swaps: tuple[tuple[int, int], ...]
    middle: str
    answer: str

    def tasks(self) -> list[client.Task]:
        """Change the question or supply a verified state while keeping the move log fixed."""
        log = "\n".join(f"{i}. Swap bins {a} and {b}." for i, (a, b) in enumerate(self.swaps, 1))
        prefix = (
            "There are seven numbered bins in a row, each containing one parcel. "
            "The bins stay fixed. A swap exchanges the two parcels in the specified bins.\n"
            f"Parcels in bins 1 through 7 at the start: {' '.join(self.initial)}\n"
            f"Perform these moves in order:\n{log}\n"
        )
        whole = (
            "After all moves, which parcels occupy bins 1 through 7, in that order? "
            "Return exactly seven uppercase letters together without separators."
        )

        def task(name: str, question: str) -> client.Task:
            return client.Task(f"{self.key}/{name}", ({"role": "user", "content": prefix + question},))

        result = [task(View.WHOLE, whole)]
        for name, step, state in (
            (View.MIDPOINT, len(self.swaps) // 2, self.middle),
            (View.FINAL, len(self.swaps), self.answer),
        ):
            result.append(
                task(name, f"Verified contents of bins 1 through 7 after move {step}: {' '.join(state)}\n" + whole)
            )
        for n in _BINS:
            result.append(
                task(f"bin-{n}", f"After all moves, which parcel occupies bin {n}? Return exactly one uppercase letter.")
            )
        return result


def inventories() -> list[Inventory]:
    """Generate disjoint move logs and avoid adjacent cancellations or matching checkpoints."""
    rng = random.Random("ih172-parcel-transfer-v1")
    seen = set()
    result = []
    for length in _LENGTHS:
        index = 0
        while index < _PER_LENGTH:
            start = "".join(rng.sample(_PARCELS, len(_PARCELS)))
            state = list(start)
            swaps = []
            middle = ""
            for step in range(1, length + 1):
                a, b = rng.choice([p for p in _PAIRS if not swaps or p != swaps[-1]])
                swaps.append((a, b))
                state[a - 1], state[b - 1] = state[b - 1], state[a - 1]
                if step == length // 2:
                    middle = "".join(state)
            answer = "".join(state)
            moves = tuple(swaps)
            if moves in seen or len({start, middle, answer}) < 3:
                continue
            seen.add(moves)
            result.append(Inventory(f"parcels/{length}/{index}", start, moves, middle, answer))
            index += 1
    return result


def panel(items: list[Inventory]) -> evaluation.Panel:
    return evaluation._panel(
        "parcel_tracking", evaluation.LONG_BUDGET, [task for item in items for task in item.tasks()]
    )


def summarize(items: list[Inventory], rows: dict) -> dict:
    """Keep the seven independent replies together for the paired comparison."""
    if rows.keys() != {task.id for item in items for task in item.tasks()}:
        raise ValueError("Unexpected or incomplete parcel panel")
    full: dict[str, list[progress.Outcome]] = defaultdict(list)
    separate: dict[str, list[progress.Outcome]] = defaultdict(list)
    diagnostics: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        level = str(len(item.swaps))
        for view in View:
            row = rows[f"{item.key}/{view}"]
            value = row["answer"].strip()
            score = report._outcome(row, item.key, level, value == item.answer, value == item.middle)
            full[view].append(score)
            d = diagnostics[f"{view}/{level}"]
            if score.finish != "stop":
                d["cutoff"] += 1
                continue
            folded = re.sub(r"[\s,]+", "", value).upper()
            d["valid_inventory"] += int("".join(sorted(value)) == _PARCELS)
            d["initial"] += int(value == item.initial)
            d["middle"] += int(value == item.middle)
            d["normalized"] += int(folded == item.answer)
            if re.fullmatch(r"[A-G]{7}", value):
                d["positions"] += sum(a == b for a, b in zip(value, item.answer, strict=True))
        components = []
        for i, expected in enumerate(item.answer, 1):
            row = rows[f"{item.key}/bin-{i}"]
            value = row["answer"].strip()
            score = report._outcome(row, item.key, level, value == expected)
            separate[str(i)].append(score)
            components.append(value if score.finish == "stop" else "")
            diagnostics[f"single/{level}"]["positions"] += int(score.correct)
            diagnostics[f"single/{level}"]["cutoff"] += int(score.finish != "stop")
        diagnostics[f"single/{level}"]["valid_inventory"] += int(
            all(len(v) == 1 for v in components) and "".join(sorted(components)) == _PARCELS
        )
    full["assembled"] = progress.all_pass(separate)
    changes = {k: progress.paired(full[View.WHOLE], v) for k, v in full.items() if k != View.WHOLE}
    return {"scores": progress.describe_groups(full), "change": changes, "diagnostics": dict(diagnostics)}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path))
@click.option("--endpoint", required=True)
@click.option("--receipt", type=click.Path(path_type=Path, exists=True, dir_okay=False))
@click.option("--mode", type=click.Choice(("preview", "collect", "report")), required=True)
@click.option("--workers", type=click.IntRange(1, 96), default=48)
def main(directory: Path, endpoint: str, receipt: Path | None, mode: str, workers: int) -> None:
    """Collect or check first answers for the matched inventory questions."""
    items = inventories()
    rows = state_eval.collect_or_load(directory, [panel(items)], evaluation.model(receipt), endpoint, workers, mode)
    if mode == "report":
        (directory / "parcel_tracking.json").write_text(
            json.dumps(summarize(items, rows), sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
