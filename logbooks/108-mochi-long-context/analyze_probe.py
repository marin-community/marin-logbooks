# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Validate the sealed paired probe output and tabulate results for the handoff."""
import csv
import json
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from random import Random
from statistics import fmean

ROOT = Path(__file__).parent
CONDITIONS = ("full", "needles_only", "copy_control")


def paired_delta(cells, before, after, by_key):
    cell_values = [
        [by_key[(source, after)]["score"] - by_key[(source, before)]["score"] for source in ids]
        for _, ids in sorted(cells.items())
    ]
    total = sum(map(len, cell_values))
    random = Random(20261202)
    samples = sorted(sum(sum(random.choices(cell, k=len(cell))) for cell in cell_values) / total for _ in range(10_000))
    return {
        "delta": sum(map(sum, cell_values)) / total,
        "stratified_paired_95ci": [samples[249], samples[9749]],
    }


def main():
    sources = {item["source"]: item for item in map(json.loads, (ROOT / "cohort.jsonl").open())}
    result = json.loads((ROOT / "summary.json").read_text())
    rows = list(map(json.loads, (ROOT / "responses.jsonl").open()))
    by_key = {(r["source"], r["condition"]): r for r in rows}
    if len(by_key) != len(rows) or by_key.keys() != {(i, c) for i in sources for c in CONDITIONS}:
        raise ValueError("Results do not contain exactly one completion for each original item and condition")
    for row in rows:
        item = sources[row["source"]]
        nonce, expected = item["gold"]["random_string_to_prepend"], item["gold"]["answer"]
        answer = row["answer"].lstrip()
        prefix_hit = answer.startswith(nonce)
        expected_score = (
            SequenceMatcher(None, answer[len(nonce) :], expected[len(nonce) :]).ratio() if prefix_hit else 0.0
        )
        if row["score"] != expected_score or row["prefix"] != prefix_hit:
            raise ValueError(f"Raw answer replay diverges for {row['source']} / {row['condition']}")
    cells = defaultdict(list)
    for source, item in sources.items():
        cells[item["nominal_bin"], item["needles"]].append(source)
    print(f"{len(sources)} items, {len(rows)} replies, {len(cells)} cells")
    for condition in CONDITIONS:
        expected = result["conditions"][condition]
        actual = fmean(by_key[(source, condition)]["score"] for source in sources)
        if abs(expected["score"] - actual) > 1e-14:
            raise ValueError(f"Score mismatch {condition}: {expected['score']} vs {actual}")
    compile_rows = []
    for (upper, needles), ids in [(("all", "all"), list(sources)), *sorted(cells.items())]:
        for condition in CONDITIONS:
            group = [by_key[(source, condition)] for source in ids]
            compile_rows.append(
                {
                    "length_bin": upper,
                    "needle_count": needles,
                    "condition": condition,
                    "score": fmean(row["score"] for row in group),
                    "items": len(group),
                    "prefix_hits": sum(row["prefix"] for row in group),
                    "wrong_turn_exact": sum(row["wrong_turn_exact"] for row in group),
                    "exact_match": sum(row["score"] == 1 for row in group),
                    "prefixed_wrong_turn_exact": sum(row["prefix"] and row["wrong_turn_exact"] for row in group),
                    "output_limit": sum(row["finish"] == "length" for row in group),
                    "maximum_prompt_tokens": max(row["usage"]["prompt_tokens"] for row in group),
                }
            )
    with (ROOT / "condition-breakdown.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(compile_rows[0]))
        writer.writeheader()
        writer.writerows(compile_rows)
    comparisons = {
        f"{after}_minus_{before}": paired_delta(cells, before, after, by_key)
        for before, after in (("full", "needles_only"), ("needles_only", "copy_control"), ("full", "copy_control"))
    }
    (ROOT / "paired-comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
