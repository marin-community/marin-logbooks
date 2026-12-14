# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Summarize complete SkyRL step metrics exported as a JSON object keyed by step number."""

import argparse
import json
import statistics
from pathlib import Path


def summarize(steps: dict[str, dict]) -> dict:
    """Exclude startup and update one. Keep evaluation time in a separate denominator."""
    ordered = sorted(steps.values(), key=lambda row: row["step"])
    if [row["step"] for row in ordered] != list(range(len(ordered))) or len(ordered) < 4:
        raise ValueError("Expected step zero, the first update and at least two consecutive warm steps")
    warm = ordered[2:]
    gpu_counts = {
        row["async/performance/configured_policy_gpus"] + row["async/performance/configured_inference_gpus"]
        for row in warm
    }
    if len(gpu_counts) != 1:
        raise ValueError("GPU count changed across warm steps")
    gpus = gpu_counts.pop()
    tokens = sum(row["async/performance/consumed_loss_tokens"] for row in warm)
    wall = sum(row["timing/step"] for row in warm)
    evaluation = sum(row["timing/step_wall/evaluation"] for row in warm)
    active = wall - evaluation
    sync = [row["timing/sync_weights"] for row in warm]
    wait = sum(row["timing/wait_for_generation_buffer"] for row in warm)
    return {
        "warm_updates": len(warm),
        "gpus": gpus,
        "loss_tokens": tokens,
        "including_evaluation": wall,
        "excluding_evaluation": active,
        "tokens_per_second_including_evaluation": tokens / wall,
        "tokens_per_second_excluding_evaluation": tokens / active,
        "tokens_per_gpu_hour_excluding_evaluation": tokens * 3600 / (gpus * active),
        "buffer_wait": wait,
        "sync_p50": statistics.median(sync),
        "sync_p95": statistics.quantiles(sync, n=20, method="inclusive")[-1],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.metrics.read_bytes())), indent=2))
