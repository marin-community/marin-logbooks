# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tabulate which candidate positions Mochi copied on the frozen MRCR probe."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

CONDITIONS = ("full", "needles_only")


def print_counts(checkpoint: str, condition: str, cohort: dict, responses: list[dict]) -> None:
    rows = [row for row in responses if row["condition"] == condition and row["source"] in cohort]
    if len(rows) != len(cohort) or {row["source"] for row in rows} != cohort.keys():
        raise ValueError(f"{checkpoint} {condition} has missing or duplicate paired responses")

    positions = Counter()
    expected_most_recent = 0.0
    for row in rows:
        item = cohort[row["source"]]
        candidates = [turn["content"] for turn in item["messages"]["needles_only"] if turn["role"] == "assistant"]
        if len(candidates) != item["needles"] or len(set(candidates)) != len(candidates):
            raise ValueError("Expected distinct candidate replies for each item")
        nonce = item["gold"]["random_string_to_prepend"]
        target = candidates.index(item["gold"]["answer"].removeprefix(nonce))
        body = row["answer"].lstrip().removeprefix(nonce)
        wrong_copy = body in candidates and body != candidates[target]
        if wrong_copy != row["wrong_turn_exact"]:
            raise ValueError("Saved wrong-turn flag disagrees with exact reply matching")
        if not wrong_copy:
            continue

        selected = candidates.index(body)
        last = len(candidates) - 1
        if selected == 0:
            positions["first"] += 1
        elif selected == last:
            positions["most_recent"] += 1
        else:
            positions["middle"] += 1
        if target != last:
            expected_most_recent += 1 / last

    print(
        f"| {checkpoint}, {condition} | {positions.total()} | {positions['first']} | "
        f"{positions['middle']} | {positions['most_recent']} | {expected_most_recent:.1f} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path, help="Frozen gzipped MRCR cohort JSONL")
    parser.add_argument("baseline", type=Path, help="Baseline responses JSONL")
    parser.add_argument("sft", type=Path, help="Post-SFT responses JSONL")
    args = parser.parse_args()

    with gzip.open(args.cohort, "rt") as stream:
        items = [json.loads(line) for line in stream]
    cohort = {item["source"]: item for item in items if item["needles"] in (4, 8)}
    if len(cohort) != 80 or Counter(item["needles"] for item in cohort.values()) != {4: 40, 8: 40}:
        raise ValueError("Expected 40 frozen items for each of four and eight candidate replies")

    print("| Checkpoint and prompt | Exact wrong copies | First | Middle | Most recent | Uniform most recent |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for checkpoint, path in (("Baseline", args.baseline), ("After SFT", args.sft)):
        with path.open() as stream:
            responses = [json.loads(line) for line in stream]
        for condition in CONDITIONS:
            print_counts(checkpoint, condition, cohort, responses)


if __name__ == "__main__":
    main()
