# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay smaller #203 sample budgets with fixed verdicts. No new model calls."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from paired import ARMS, GPQA, STRATA, load_rows, stratum


def quotas(sizes: list[int], n: int) -> list[int]:
    """Reproduce the caps and ordered redistribution in #203 r9_judge.py."""
    counts = [min(size, round(n * w / 30)) for size, w in zip(sizes, (16, 9, 5), strict=True)]
    for i, size in enumerate(sizes):
        counts[i] += min(n - sum(counts), size - counts[i])
    assert sum(counts) == n and all(counts)
    return counts


def replay(items: list[dict], pops: dict, n: int) -> tuple[float, float]:
    sizes = [pops[k] for k in STRATA]
    counts = quotas(sizes, n)
    any_rate = ramble = 0.0
    for k, size, selected in zip(STRATA, sizes, counts, strict=True):
        sample = [r["final_label"] for r in items if r["stratum"] == k][:selected]
        assert len(sample) == selected
        tally = Counter(sample)
        valid = selected - tally["error"]
        assert valid > 0
        weight = size / sum(sizes)
        any_rate += weight * (1 - tally["no_loop"] / valid)
        ramble += weight * tally["rambling_loop"] / valid
    return any_rate, ramble


def design(records: list[dict], blind: list[dict]) -> None:
    """Compare design standard deviations on fixed, independent blind-judge labels."""
    labels = {v["blind_id"]: v["label"] for v in blind}
    assert len(labels) == len(blind) == len(records) == 720
    trials = {a: [r for r in records if r["arm"] == a] for a in ARMS}
    for a in ARMS:
        assert [r["uid"] for r in trials[a]] == [r["uid"] for r in trials[ARMS[0]]]
        assert all(len({r["question"] for r in trials[a][i : i + 3]}) == 1 for i in range(0, 240, 3))
    for target in (("strict_loop", "rambling_loop"), ("rambling_loop",)):
        fields = {}
        variance = {}
        for arm, rows in trials.items():
            y = np.array([int(labels[r["blind_id"]] in target) for r in rows])
            fields[arm] = y
            cells = [y[[stratum(r) == g for r in rows]] for g in STRATA]
            counts = quotas([len(c) for c in cells], 60)
            variance[arm] = sum(
                (len(c) / 240) ** 2 * (1 - n / len(c)) * np.var(c, ddof=1) / n
                for c, n in zip(cells, counts, strict=True)
            )
        for a in (ARMS[0], ARMS[1]):
            b = ARMS[2]
            d = (fields[b] - fields[a]).reshape(80, 3)
            # Simple random sample of 60 questions, then one common random attempt per question.
            per_question = (1 - 60 / 80) * np.var(d.mean(axis=1), ddof=1) / 60 + np.var(d, axis=1).mean() / 60
            # Simple random sample of 20 whole questions with all three attempts each.
            whole = (1 - 20 / 80) * np.var(d.mean(axis=1), ddof=1) / 20
            print(
                target,
                b,
                "minus",
                a,
                "delta",
                d.mean(),
                "SD, #203, 60x1, 20x3",
                np.sqrt([variance[a] + variance[b], per_question, whole]),
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("verdicts", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("trials", type=Path)
    parser.add_argument("--blind", type=Path)
    args = parser.parse_args()
    records = load_rows(args.verdicts)
    report = json.loads(args.report.read_text())["arms"]
    for arm in ARMS:
        for n in (30, 60, 70):
            values = []
            for b, info in report[arm]["per_benchmark"].items():
                part = [r for r in records if (r["arm"], r["benchmark"]) == (arm, b)]
                rate, ramble = replay(part, info["pop_counts"], n)
                if n == 70:
                    assert abs(rate - info["any_loop_rate"]) < 0.0000051
                values.append((rate, info["n_pop"]))
                if b == GPQA:
                    print(arm, n, "GPQA", quotas([info["pop_counts"][k] for k in STRATA], n), rate, ramble)
            rates, weights = zip(*values, strict=True)
            print("macro, pooled", np.mean(rates), np.average(rates, weights=weights))
    if args.blind:
        design(load_rows(args.trials), load_rows(args.blind))


if __name__ == "__main__":
    main()
