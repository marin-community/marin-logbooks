# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Figure 1 minima, checking a procedural filter separately from printed agreement."""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import yaml

# Eligibility, metric and method IDs from the panel scripts linked in notebook.md.
ARMS = (
    "dclm_repro",
    "nemotron_repro_full",
    "nemotron_repro_org",
    "fineweb_repro",
    "resiliparse_c075",
    "gc_llm_c075",
    "gc_cascade_c075",
)
DIMENSIONS = (512, 1536, 2432)
SUFFIX = "_10k_mix_olmixexact_lambda0p01"


@dataclass(frozen=True)
class Point:
    arm: str
    dim: int
    loss: float


def printed(x: float) -> str:
    return str(Decimal(str(x)).quantize(Decimal("0.000001"), rounding=ROUND_HALF_EVEN))


def sql_answer(rows: list[Point]) -> dict[str, str]:
    """Reference using independent grouping, filtering and reduction in SQLite."""
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE runs(arm TEXT, dim INTEGER, loss REAL)")
        conn.executemany("INSERT INTO runs VALUES (?,?,?)", [(r.arm, r.dim, r.loss) for r in rows])
        result = conn.execute("SELECT arm, min(loss) FROM runs WHERE dim IN (512,1536,2432) GROUP BY arm")
        return {arm: printed(loss) for arm, loss in result}


def panels(directory: Path) -> dict[str, list[Point]]:
    """Use the seven named series. Perturb all series without consulting printed results."""
    points = json.loads((directory / "points.json").read_text())
    aliases = {name + SUFFIX: name for name in ARMS}
    original = [Point(aliases[p["method"]], p["dim"], p["value"]) for p in points if p["method"] in aliases]
    removed = set()
    decoys = []
    for arm in ARMS:
        eligible = [i for i, p in enumerate(original) if p.arm == arm and p.dim in DIMENSIONS]
        if len(eligible) < 2:
            raise ValueError(f"Too few observations for {arm}")
        best = min(eligible, key=lambda i: original[i].loss)
        removed.add(best)
        decoys.append(Point(arm, 1024, original[best].loss - 0.1))
    return {
        "original": original,
        "reverse": original[::-1],
        "ineligible": original + decoys,
        "drop_best": [p for i, p in enumerate(original) if i not in removed],
    }


def answers(rows: list[Point], arm: str) -> dict[str, str]:
    """Compare correct sorting with two shortcuts based on observed values."""
    group = [p for p in rows if p.arm == arm]
    allowed = sorted(p.loss for p in group if p.dim in DIMENSIONS)
    return {
        "sorted": printed(allowed[0]),
        "any_dim": printed(min(p.loss for p in group)),
        "first": printed(group[0].loss),
    }


def registry(directory: Path) -> dict[str, str]:
    spec = yaml.safe_load((directory / "register.yaml").read_text())
    headline = next(item for item in spec["artifacts"] if item["id"] == "fig:headline-figure")
    return {
        item["key"].split(":")[1]: item["text"] for item in headline["printed"] if item["key"].startswith("min_loss:")
    }


def evaluate(directory: Path) -> dict:
    """Score each method on every panel and retain the results of the full-family check."""
    results = {}
    printed_values = registry(directory)
    assert set(printed_values) == set(ARMS)
    for label, rows in panels(directory).items():
        expected = sql_answer(rows)
        assert set(expected) == set(ARMS)
        counts = {}
        for arm in ARMS:
            submitted = answers(rows, arm) | {"copied": printed_values[arm]}
            for method, value in submitted.items():
                counts[method] = counts.get(method, 0) + int(value == expected[arm])
        results[label] = {
            "n": len(rows),
            "matches": counts,
            "full_pass": [k for k, v in counts.items() if v == len(ARMS)],
        }
    return results
