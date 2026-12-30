# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Summarize completed regression runs from Iris result logs and object names."""

import json
import sys
from pathlib import Path
from statistics import correlation, fmean, pstdev

from experiments.post_training.pedagogical_rl.regression import dataset, metrics


def main(log: Path, inventory: Path) -> None:
    train, test = dataset()
    records = [
        json.loads(line.split("result ", 1)[1]) for line in log.read_text().splitlines() if 'result {"id":' in line
    ]
    expected = {"complete.json"}
    conditions = sorted({(r["budget"], r["role"]) for r in records})
    if len(conditions) > 1:
        assert len(conditions) == 6
    for budget, role in conditions:
        split = train if role == "teacher" else test
        examples = {row.id: row.score for row in (train[::15] if len(conditions) > 1 else split)}
        rows = [r for r in records if r["budget"] == budget and r["role"] == role]
        assert len(rows) == len(examples)
        assert {r["id"]: r["gold"] for r in rows} == examples
        expected.update(f"{budget}-{role}-{key}.json" for key in examples)
        valid = [r for r in rows if r["score"] is not None]
        lessons = [r for r in rows if "reachability" in r]
        report = {
            "role": role,
            "budget": budget,
            "references": sum(r["leak"] for r in rows),
            "thinking": sum(r["complete_thinking"] for r in rows),
            "valid": len(valid),
            "lessons": len(lessons),
            "forced": sum(r["forced"] for r in rows),
            "truncated": sum(r["finish"] == "length" for r in rows),
            "tokens": sum(r["tokens"] - int(r["forced"]) for r in rows),
            "valid_mae": fmean(abs(r["score"] - r["gold"]) for r in valid) if valid else None,
        }
        if role == "student":
            gold = [r["gold"] for r in rows]
            predictions = [r["score"] for r in rows]
            report.update(metrics(gold, predictions))
            y = [x if x is not None else 0.0 for x in predictions]
            report.update(
                gold_mean=fmean(gold), mean=fmean(y), sd=pstdev(y), pearson=correlation(gold, y) if pstdev(y) else None
            )
        else:
            report["within_one"] = sum(abs(r["score"] - r["gold"]) <= 1 for r in lessons)
            report["mean_reachability"] = fmean(r["reachability"] for r in lessons) if lessons else None
        print(json.dumps(report))
    assert set(inventory.read_text().splitlines()) == expected


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
