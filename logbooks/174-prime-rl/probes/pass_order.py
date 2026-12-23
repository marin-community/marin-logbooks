# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.3.5", "msgspec==0.21.1"]
# ///

"""Compare two idealized synchronization patterns on the same synthetic full packs."""

import random
from statistics import median

from prime_rl.trainer.rl.planner import balanced_partition

WIDTH = 262_144
SHUFFLES = 100
DOCUMENTS_PER_PACK = {
    "regular": (1, 2, 4, 8) * 8,
    "uneven": (1,) * 3 + (2,) * 5 + (4,) * 10 + (8,) * 14,
}


def causal_pairs(documents: int) -> int:
    """Count query-key pairs for equally sized, mutually isolated causal documents."""
    length, remainder = divmod(WIDTH, documents)
    assert remainder == 0
    return documents * (length * (length + 1) // 2)


def normalized_work(costs: list[int], assignment: list[list[int]]) -> tuple[float, float]:
    """Return largest lane total and sum of pass maxima, each relative to mean lane total."""
    assert sorted(i for lane in assignment for i in lane) == list(range(len(costs)))
    mean = sum(costs) / len(assignment)
    lane_peak = max(sum(costs[i] for i in lane) for lane in assignment)
    pass_peak_sum = sum(max(costs[i] for i in wave) for wave in zip(*assignment, strict=True))
    assert lane_peak <= pass_peak_sum
    return lane_peak / mean, pass_peak_sum / mean


def compare(document_counts: tuple[int, ...], lanes: int) -> None:
    results = {}
    for seed in range(SHUFFLES):
        costs = [causal_pairs(count) for count in document_counts]
        random.Random(seed).shuffle(costs)
        partition = balanced_partition(costs, lanes)
        assignments = {
            "input_order": [list(range(i, len(costs), lanes)) for i in range(lanes)],
            "prime": partition,
            "prime_sorted": [sorted(lane, key=lambda i: -costs[i]) for lane in partition],
        }
        for name, assignment in assignments.items():
            results.setdefault(name, []).append(normalized_work(costs, assignment))
    for name, samples in results.items():
        lane, wave = zip(*samples, strict=True)
        print(f"{lanes} {name} {median(lane):.4f} {median(wave):.4f}")
    improved = sum(b[1] < a[1] for a, b in zip(results["prime"], results["prime_sorted"], strict=True))
    print(f"sorting improved the pass metric in {improved}/{SHUFFLES} shuffles")


if __name__ == "__main__":
    for fixture, counts in DOCUMENTS_PER_PACK.items():
        print(fixture, "lanes plan median_peak_lane median_sum_pass_maxima")
        for size in (4, 8):
            compare(counts, size)
