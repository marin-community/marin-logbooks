# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print a compact digest of rollout JSONL stored in object storage.

Reads happen inside an in-region Iris task so no object-storage traffic leaves
the cluster; the digest is small enough to live in the task log.
"""

import argparse
import json
from collections import Counter

from rigging.filesystem.storage_path import StoragePath


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s3", required=True)
    parser.add_argument("--code-chars", type=int, default=0, help="print this many characters of submitted code")
    args = parser.parse_args()
    rewards: list[float] = []
    lines = []
    with StoragePath(args.s3).open("rt") as handle:
        for line in handle:
            record = json.loads(line)
            reward = record.get("reward")
            if isinstance(reward, (int, float)):
                rewards.append(float(reward))
            lines.append(record)
    print(
        json.dumps(
            {
                "episodes": len(lines),
                "mean_reward": sum(rewards) / len(rewards) if rewards else None,
                "nonzero": sum(1 for value in rewards if value > 0),
                "rewards": Counter(round(value, 4) for value in rewards),
            },
            indent=2,
        )
    )
    for record in lines:
        task = record.get("task") or {}
        steps = []
        for event in record.get("events", []):
            observation = event.get("observation") or {}
            if observation.get("speedup") is not None or observation.get("compilation_success") is not None:
                steps.append(
                    {
                        "compile": observation.get("compilation_success"),
                        "correct": observation.get("correctness_pass"),
                        "speedup": observation.get("speedup"),
                        "diff": observation.get("max_diff"),
                        "error": (observation.get("compilation_error") or "")[:500],
                        "feedback": (observation.get("feedback") or "")[:500],
                    }
                )
        print(
            json.dumps(
                {
                    "episode": record.get("episode"),
                    "task": task,
                    "reward": record.get("reward"),
                    "turns": record.get("turns"),
                    "steps": steps,
                }
            )
        )
        if args.code_chars:
            for event in record.get("events", []):
                if event.get("code"):
                    print("CODE:", event["code"][: args.code_chars].replace("\n", "\\n"))


if __name__ == "__main__":
    main()
