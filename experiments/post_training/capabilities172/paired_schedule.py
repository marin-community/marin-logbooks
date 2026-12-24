# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare early Twins and Apart decisions on shared questions after interruptions."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from experiments.post_training.capabilities172 import audit, practice_pairs, progress
from experiments.post_training.hierarchy163.edit_report import _interval, _paired

EVALUATIONS = (0, 12)
WINDOWS = ((1, 12), (13, 17))
SAMPLES = 4


@dataclass(frozen=True)
class Prefix:
    events: list[practice_pairs.Practice]
    replies: dict[str, dict[str, Counter[str]]]
    validation: dict[int, dict[str, dict[str, list[progress.Outcome]]]]


def reply_counts(tasks: dict[str, audit.Expected], consumed: list[dict]) -> dict[str, dict[str, Counter[str]]]:
    """Score consumed replies against both targets even if the other rule comes in a later batch."""
    result: dict[str, dict[str, Counter[str]]] = {f"{start}-{end}": defaultdict(Counter) for start, end in WINDOWS}
    for row in consumed:
        question, rule = row["task_id"].rsplit("-", 1)
        if rule not in practice_pairs.RULES:
            continue
        original, edited = (tasks[f"{question}-{name}"] for name in practice_pairs.RULES)
        if (
            original.domain != edited.domain
            or original.prompt[-1] != edited.prompt[-1]
            or original.prompt == edited.prompt
            or original.answer.strip() == edited.answer.strip()
        ):
            raise ValueError(f"Unmatched targets or requests for {question}")
        foil = edited if rule == "freeze" else original
        if row["finish"] == "length":
            outcome = "length"
        elif row["finish"] != "stop":
            raise ValueError(f"Unexpected finish for {question}")
        elif row["exact_and_normal_stop"]:
            outcome = "correct"
        elif row["visible"].strip() == foil.answer.strip():
            outcome = "opposite"
        else:
            outcome = "other"
        window = next(f"{start}-{end}" for start, end in WINDOWS if start <= row["batch"] <= end)
        result[window][f"{original.domain}/{rule}"][outcome] += 1
    return result


def read_prefix(training: Path, run: Path) -> Prefix:
    """Load the same horizon from a verified training prefix or a full run."""
    if not json.loads((run / "audit.json").read_text())["verified"]:
        raise ValueError(f"Unverified training data at {run}")
    tasks = audit.read_tasks(training / "train.parquet")
    end = WINDOWS[-1][1]
    with (run / "decisions.jsonl").open() as responses:
        rows = [json.loads(line) for line in responses]
    consumed = [r for r in rows if r["phase"] == "train" and r["batch"] is not None and r["batch"] <= end]
    events = practice_pairs.prefix_observations(tasks, consumed, end)
    validation = progress.validation_panels(
        (r for r in rows if r["phase"] == "eval" and r["evaluation_step"] in EVALUATIONS), False, EVALUATIONS
    )
    return Prefix(events, reply_counts(tasks, consumed), validation)


def _counts(events: list[practice_pairs.Practice]) -> Counter:
    return Counter(
        groups=len(events),
        correct=sum(e.stopped_correct for e in events),
        mixed=sum(e.mixed for e in events),
        sampled=sum(e.stopped_correct > 0 for e in events),
        length=sum(e.truncated for e in events),
    )


def matched_frozen(left: list[practice_pairs.Practice], right: list[practice_pairs.Practice]) -> dict:
    """Pair the four-draw success counts by prompt and keep the whole group in each resample."""
    diffs = []
    samples = []
    for arm in (left, right):
        samples.append({e.task.task_id: (e.task.domain, e.stopped_correct > 0) for e in arm})
    if not left or len(samples[0]) != len(left):
        raise ValueError("Expected distinct frozen questions")
    for a, b in zip(left, right, strict=True):
        if a.batch != b.batch or a.task != b.task or not a.task.task_id.endswith("-freeze"):
            raise ValueError("Expected identical frozen requests and batches")
        diffs.append((a.task.domain, b.stopped_correct - a.stopped_correct))
    return {
        "left": _counts(left),
        "right": _counts(right),
        "gain": sum(d for _, d in diffs) / (SAMPLES * len(diffs)),
        "interval_95": [v / SAMPLES for v in _interval(diffs)],
        "any_pass": _paired(samples[0], samples[1]),
    }


def compare(left: Prefix, right: Prefix) -> dict:
    """Use comparable requests for paired differences and keep rotated examples separate."""
    windows = {}
    for start, end in WINDOWS:
        frozen, updated = [], []
        for arm in (left, right):
            current = [e for e in arm.events if start <= e.batch <= end]
            frozen.append([e for e in current if e.task.task_id.endswith("-freeze")])
            updated.append(_counts([e for e in current if e.task.task_id.endswith("-update")]))
        expected = 32 * (end - start + 1)
        if any(len(f) != expected or u["groups"] != expected for f, u in zip(frozen, updated, strict=True)):
            raise ValueError("Expected 32 groups of each rule per update")
        windows[f"{start}-{end}"] = {
            "frozen": matched_frozen(*frozen),
            "authorized_counts": updated,
            "replies": [arm.replies[f"{start}-{end}"] for arm in (left, right)],
        }
    validation = {
        step: {
            panel: progress.compare(left.validation[step][panel], right.validation[step][panel])
            for panel in ("simple", "long")
        }
        for step in EVALUATIONS
    }
    return {"training": windows, "validation": validation}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("left", "right"):
        parser.add_argument(f"--{side}", type=Path, nargs=2, required=True, metavar=("TASKS", "AUDIT"))
    args = parser.parse_args()
    print(json.dumps(compare(read_prefix(*args.left), read_prefix(*args.right)), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
