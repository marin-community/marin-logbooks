# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Summarize completed training-set probes from Iris result logs and object names."""

import json
import sys
from itertools import product
from pathlib import Path
from statistics import fmean

from experiments.post_training.pedagogical_rl.regression import dataset, metrics


def main(log: Path, inventory: Path) -> None:
    train, _ = dataset()
    examples = {row.id: row.score for row in train[::15]}
    records = [
        json.loads(line.split("result ", 1)[1]) for line in log.read_text().splitlines() if 'result {"id":' in line
    ]
    expected = {"complete.json"}
    for budget, role in product([0, 2048, 8192], ["teacher", "student"]):
        rows = [r for r in records if r["budget"] == budget and r["role"] == role]
        assert len(rows) == len(examples)
        assert {r["id"]: r["gold"] for r in rows} == examples
        expected.update(f"{budget}-{role}-{key}.json" for key in examples)
        valid = [r for r in rows if r["score"] is not None]
        lessons = [r for r in rows if "reachability" in r]
        report = {
            "role": role,
            "budget": budget,
            "valid": len(valid),
            "lessons": len(lessons),
            "forced": sum(r["forced"] for r in rows),
            "truncated": sum(r["finish"] == "length" for r in rows),
            "tokens": sum(r["tokens"] - int(r["forced"]) for r in rows),
            "valid_mae": fmean(abs(r["score"] - r["gold"]) for r in valid),
        }
        if role == "student":
            report.update(metrics([r["gold"] for r in rows], [r["score"] for r in rows]))
        else:
            report["within_one"] = sum(abs(r["score"] - r["gold"]) <= 1 for r in lessons)
            report["mean_reachability"] = fmean(r["reachability"] for r in lessons)
        print(json.dumps(report))
    assert set(inventory.read_text().splitlines()) == expected


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
