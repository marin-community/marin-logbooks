# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the five paired long-run trajectories, checking all 162 ablation masks at each probe."""

import argparse
import csv
from pathlib import Path

import numpy as np
from replication import probe_values
from scipy.stats import t

ARMS = ("resbase", "resequal", "reslin", "ressig")
SEEDS = range(5, 10)
PROBES = sorted([512, 1536, *range(1024, 12289, 1024)])
SCREEN = 5120
FINAL = 12288


def paired_summary(differences: np.ndarray, comparisons: int) -> str:
    """Summarize a vector with one difference per seed."""
    n = len(differences)
    mean = differences.mean()
    margin = t.ppf(1 - 0.025 / comparisons, n - 1) * differences.std(ddof=1) / np.sqrt(n)
    return f"{mean:+.6f} [{mean - margin:+.6f}, {mean + margin:+.6f}] lower {(differences < 0).sum()}/{n}"


def read_probes(folder: Path, through: int) -> list[dict]:
    rows = []
    for seed in SEEDS:
        for arm in ARMS:
            run = f"mdh-long-{arm}-s{seed}-1223"
            for step in PROBES:
                if step > through:
                    break
                values = probe_values(folder, run, arm, step, late=True)
                rows.append(dict(seed=seed, arm=arm, step=step, **values))
    return rows


def summarize(rows: list[dict], through: int):
    losses = {(row["seed"], row["arm"], row["step"]): row["intact"] for row in rows}
    steps = [step for step in PROBES if step <= through]
    intact = {arm: np.array([[losses[seed, arm, step] for seed in SEEDS] for step in steps]) for arm in ARMS}
    print("step", *ARMS)
    for i, step in enumerate(steps):
        print(step, *(f"{intact[arm][i].mean():.6f}" for arm in ARMS))
    if through < FINAL:
        return
    for arm in ARMS[1:]:
        print(arm, "vs control", paired_summary((intact[arm] - intact["resbase"])[-1], 1))
    for arm in ("reslin", "ressig"):
        gap = intact[arm] - intact["resequal"]
        print(arm, "vs equal", paired_summary(gap[-1], 2))
        print("gap change since 5120", paired_summary(gap[-1] - gap[steps.index(SCREEN)], 1))
        print(
            "lower than uniform after 5120",
            [step for step, delta in zip(steps, gap.mean(axis=1), strict=True) if step > SCREEN and delta < 0],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--through", type=int, choices=PROBES, default=FINAL)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    rows = read_probes(args.folder, args.through)
    summarize(rows, args.through)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
