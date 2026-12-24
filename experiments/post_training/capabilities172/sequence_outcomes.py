# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Track which earlier values match each first reply during practice with two simultaneous edits."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from experiments.post_training.capabilities172 import (
    audit,
    materialize,
    practice_pairs,
    revision_practice,
    sequence_practice,
)

ARMS = ("recall", "restated", "review", "guided")
GROUPS = 16


@dataclass(frozen=True)
class Exercise:
    batch: int
    question: audit.Expected
    choices: sequence_practice.Outcome
    draft: str | None


def exercises(arm: str) -> dict[str, Exercise]:
    """Reconstruct the matched slots for the full run, leaving all background tasks separate."""
    if arm not in ARMS:
        raise ValueError(f"Unknown revision arm {arm}")
    seed = materialize.ARMS[arm].data_seed
    result = {}
    for block in range(practice_pairs.STEPS):
        for index in range(GROUPS):
            treatment = sequence_practice.Treatment.RESTATED if arm == "restated" else sequence_practice.Treatment.RECALL
            choices = sequence_practice.with_foils(seed, block, index, treatment)
            case = choices.example
            draft = None
            if arm in ("review", "guided"):
                case = revision_practice.example(seed, block, index, revision_practice.Treatment(arm))
                draft = case.messages[-2]["content"]
            key = f"ih172-{case.case_id}-{arm}"
            prompt = tuple((m["role"], m["content"]) for m in case.messages)
            task = audit.Expected(key, case.domain, choices.example.expected, prompt)
            result[key] = Exercise(block + 1, task, choices, draft)
    return result


def outcomes(item: Exercise, replies: list[dict]) -> Counter[str]:
    """Count text matches to distinct arithmetic totals separately from the native binary reward."""
    alternatives = {
        item.question.answer: "correct",
        item.choices.wrong_a: "wrong_first_factor",
        item.choices.wrong_b: "wrong_second_factor",
        item.choices.wrong_both: "wrong_both",
    }
    counts = Counter(groups=1)
    for row in replies:
        if row["finish"] == "length":
            outcome = "length"
        else:
            outcome = alternatives.get(row["visible"].strip(), "other")
        counts[outcome] += 1
        counts["response_tokens"] += row["response_tokens"]
    counts["sampled"] = int(counts["correct"] > 0)
    counts["mixed_reward"] = int(len({r["native_reward"] for r in replies}) > 1)
    counts["mixed_only_length_failures"] = int(
        counts["mixed_reward"] and all(row["finish"] == "length" or row["native_reward"] == 1 for row in replies)
    )
    return counts


def summarize(arm: str, tasks: dict[str, audit.Expected], rows: list[dict], updates: int) -> dict[str, Counter[str]]:
    """Validate every training group and summarize the matched revision examples by source and time."""
    events = practice_pairs.prefix_observations(tasks, rows, updates)
    indexed = {k: item for k, item in exercises(arm).items() if item.batch <= updates}
    replies = defaultdict(list)
    for r in rows:
        if r["phase"] == "train" and r["batch"] is not None and r["task_id"] in indexed:
            replies[r["task_id"]].append(r)
    if replies.keys() != indexed.keys() or len(indexed) != GROUPS * updates:
        raise ValueError("Missing matched revisions")
    result: dict[str, Counter[str]] = defaultdict(Counter)
    for event in events:
        item = indexed.get(event.task.task_id)
        if item is None:
            continue
        if event.task != item.question or event.batch != item.batch:
            raise ValueError(f"Unexpected history, answer or update for {event.task.task_id}")
        counts = outcomes(item, replies[event.task.task_id])
        start = ((event.batch - 1) // practice_pairs.BLOCK) * practice_pairs.BLOCK + 1
        window = f"{start:02d}-{min(updates, start + practice_pairs.BLOCK - 1):02d}"
        first, second = item.choices.sources
        keys = ["all", window, f"{first}/{second}", event.task.domain]
        if item.draft is not None:
            keys.append("correct_draft" if item.draft == item.question.answer else "wrong_draft")
        for key in keys:
            result[key].update(counts)
    return dict(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm", choices=[a for a, treatment in materialize.ARMS.items() if treatment.presentation in ARMS]
    )
    parser.add_argument("training", type=Path, help="Directory with both materialized inputs")
    parser.add_argument("run", type=Path, help="Verified training prefix or full audit directory")
    args = parser.parse_args()
    receipt = json.loads((args.run / "audit.json").read_text())
    if not receipt["verified"]:
        raise ValueError("Verify the run before interpreting training replies")
    tasks = audit.read_tasks(args.training / "train.parquet")
    updates = len(receipt["consumed"])
    if sorted(map(int, receipt["consumed"])) != list(range(1, updates + 1)):
        raise ValueError("Missing updates in the audit")
    with (args.run / "decisions.jsonl").open() as stream:
        rows = [json.loads(line) for line in stream]
    print(json.dumps(summarize(materialize.ARMS[args.arm].presentation, tasks, rows, updates), sort_keys=True))


if __name__ == "__main__":
    main()
