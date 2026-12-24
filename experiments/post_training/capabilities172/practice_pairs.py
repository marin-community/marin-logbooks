# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure when opposing edits enter training and which generate a reward difference."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from experiments.post_training.capabilities172 import advantage_lengths, audit

RULES = ("freeze", "update")
STEPS = 25
GROUPS_PER_STEP = 128
BLOCK = 5


@dataclass(frozen=True)
class Practice:
    task: audit.Expected
    batch: int
    policy: int
    stopped_correct: int
    mixed: bool
    truncated: int


def observations(tasks: dict[str, audit.Expected], rows: list[dict]) -> list[Practice]:
    """Check archived groups against the ordered training prefix before pairing them."""
    return prefix_observations(tasks, rows, STEPS)


def prefix_observations(tasks: dict[str, audit.Expected], rows: list[dict], updates: int) -> list[Practice]:
    """Validate the exact set of completed updates from an independently audited prefix."""
    if not 1 <= updates <= STEPS:
        raise ValueError(f"Invalid training prefix length {updates}")
    consumed = [r for r in rows if r["phase"] == "train" and r["batch"] is not None]
    advantage_lengths.summarize(consumed)
    prefix = list(tasks)[: updates * GROUPS_PER_STEP]
    groups = defaultdict(list)
    for r in consumed:
        groups[r["task_id"]].append(r)
    if len(prefix) != updates * GROUPS_PER_STEP or set(prefix) != groups.keys():
        raise ValueError("Training did not consume the expected prefix")
    result = []
    for position, task_id in enumerate(prefix):
        group = groups[task_id]
        task = tasks[task_id]
        batch = 1 + position // GROUPS_PER_STEP
        if len(group) != 4 or any(
            r["batch"] != batch or r["expected"] != task.answer or not r["prompt_matched"] for r in group
        ):
            raise ValueError(f"Wrong update, prompt or target for {task_id}")
        positives = sum(r["native_reward"] for r in group)
        result.append(
            Practice(
                task,
                batch,
                group[0]["policy_step"],
                sum(r["exact_and_normal_stop"] for r in group),
                0 < positives < len(group),
                sum(r["finish"] == "length" for r in group),
            )
        )
    return result


def summarize(events: list[Practice]) -> dict:
    """Report version gaps separately from batch gaps, plus pass and mixed reward counts."""
    edits = defaultdict(dict)
    blocks = defaultdict(Counter)
    for event in events:
        case, role = event.task.task_id.rsplit("-", 1)
        if role not in RULES:
            continue
        if role in edits[case]:
            raise ValueError(f"Repeated practice for {case} under {role}")
        edits[case][role] = event
        end = ((event.batch - 1) // BLOCK + 1) * BLOCK
        blocks[f"{end}/{role}"].update(
            groups=1,
            mixed=int(event.mixed),
            correct=event.stopped_correct,
            sampled=int(event.stopped_correct > 0),
            length=event.truncated,
        )
    pairs = Counter()
    batch_gaps = Counter()
    policy_gaps = Counter()
    by_gap = defaultdict(Counter)
    for case, roles in edits.items():
        if len(roles) == 1:
            continue
        freeze, update = (roles[r] for r in RULES)
        left, right = freeze.task, update.task
        if left.prompt[-1] != right.prompt[-1] or left.prompt == right.prompt or left.answer == right.answer:
            raise ValueError(f"Expected identical user message and opposite policies and targets for {case}")
        gap = update.batch - freeze.batch
        version_gap = update.policy - freeze.policy
        batch_gaps[gap] += 1
        policy_gaps[version_gap] += 1
        facts = Counter(
            pairs=1,
            mixed_both=int(freeze.mixed and update.mixed),
            mixed_neither=int(not freeze.mixed and not update.mixed),
            sampled_both=int(min(freeze.stopped_correct, update.stopped_correct) > 0),
            correct_crosses=freeze.stopped_correct * update.stopped_correct,
        )
        pairs.update(facts)
        by_gap[gap].update(facts)
    if not edits or (pairs and len(edits) != pairs["pairs"]):
        raise ValueError("Expected a fully paired or fully unpaired edit schedule")
    return dict(
        inputs=len(edits),
        blocks=dict(blocks),
        pairs=pairs,
        by_gap=dict(by_gap),
        batch_gaps=batch_gaps,
        policy_gaps=policy_gaps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folders", type=Path, nargs="+", help="Audited directories containing train.parquet and decisions.jsonl"
    )
    args = parser.parse_args()
    for folder in args.folders:
        tasks = audit.read_tasks(folder / "train.parquet")
        with (folder / "decisions.jsonl").open() as stream:
            events = observations(tasks, [json.loads(s) for s in stream])
        print(json.dumps({"run": folder.name, **summarize(events)}, sort_keys=True))


if __name__ == "__main__":
    main()
