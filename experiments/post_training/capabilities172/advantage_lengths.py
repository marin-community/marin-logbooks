# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Describe unshaped RLOO-N outcome signals in recorded groups of four.

Weighted-token columns sum response tokens times absolute outcome advantage,
represented in thirds. They are not gradient magnitudes. The stopped-only
contrast is descriptive, not a counterfactual training run.
"""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

_FIELDS = (
    "groups",
    "mixed",
    "mixed_only_length_failures",
    "mixed_stopped_only",
    "positive_stop",
    "positive_length",
    "negative_length",
    "negative_stop",
    "positive_stop_vs_length_pairs",
    "positive_vs_length_pairs",
    "positive_stop_vs_stopped_loss_pairs",
    "positive_weighted_tokens_thirds",
    "positive_length_weighted_tokens_thirds",
    "negative_length_weighted_tokens_thirds",
    "negative_stop_weighted_tokens_thirds",
)


def summarize(rows: Iterable[dict]) -> dict:
    """Summarize consumed training rows by batch and across batches."""
    groups = defaultdict(list)
    for row in rows:
        if row["phase"] == "train" and row["batch"] is not None:
            groups[(row["batch"], row["native_uid"], row["policy_step"])].append(row)
    if not groups:
        raise ValueError("No consumed training groups")
    updates = defaultdict(Counter)
    for (batch, _, _), group in groups.items():
        if (
            len(group) != 4
            or {r["repetition_index"] for r in group} != set(range(4))
            or len({r["task_id"] for r in group}) != 1
            or len({r["group_id"] for r in group}) != 1
        ):
            raise ValueError("Expected four unique repetitions of one input and group")
        for row in group:
            if (
                type(row["native_reward"]) not in (int, float)
                or row["native_reward"] not in (0, 1)
                or row["finish"] not in ("stop", "length")
                or type(row["response_tokens"]) is not int
                or row["response_tokens"] < 0
            ):
                raise ValueError("Invalid binary reward, finish, or response token count")
            exact = row["visible"].strip() == row["expected"]
            if (
                row["exact_trimmed_visible"] != exact
                or row["native_reward"] != int(exact)
                or row["exact_and_normal_stop"] != (exact and row["finish"] == "stop")
            ):
                raise ValueError("Native reward and visible-answer audit disagree")
        positives = sum(int(r["native_reward"]) for r in group)
        pos_stop = sum(r["native_reward"] == 1 and r["finish"] == "stop" for r in group)
        pos_length = sum(r["native_reward"] == 1 and r["finish"] == "length" for r in group)
        neg_stop = sum(r["native_reward"] == 0 and r["finish"] == "stop" for r in group)
        neg_length = sum(r["native_reward"] == 0 and r["finish"] == "length" for r in group)
        counts = Counter(
            groups=1,
            mixed=int(0 < positives < 4),
            mixed_only_length_failures=int(0 < positives < 4 and neg_stop == 0),
            mixed_stopped_only=int(pos_stop > 0 and neg_stop > 0),
            positive_stop=pos_stop,
            positive_length=pos_length,
            negative_length=neg_length,
            negative_stop=neg_stop,
            positive_stop_vs_length_pairs=pos_stop * neg_length,
            positive_vs_length_pairs=positives * neg_length,
            positive_stop_vs_stopped_loss_pairs=pos_stop * neg_stop,
        )
        for row in group:
            numerator = 4 - positives if row["native_reward"] == 1 else positives
            weight = numerator * row["response_tokens"]
            if row["native_reward"] == 1:
                counts["positive_weighted_tokens_thirds"] += weight
                if row["finish"] == "length":
                    counts["positive_length_weighted_tokens_thirds"] += weight
            else:
                counts[f"negative_{row['finish']}_weighted_tokens_thirds"] += weight
        updates[batch].update(counts)
    total = Counter()
    for counts in updates.values():
        total.update(counts)
    return {
        "all": {key: total[key] for key in _FIELDS},
        "updates": {batch: {key: counts[key] for key in _FIELDS} for batch, counts in sorted(updates.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="native decisions.jsonl files")
    args = parser.parse_args()
    for path in args.paths:
        with path.open() as stream:
            result = summarize(json.loads(line) for line in stream)
        print(json.dumps({"path": str(path), **result}, sort_keys=True))


if __name__ == "__main__":
    main()
