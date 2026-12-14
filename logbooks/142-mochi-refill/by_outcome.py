# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate normally graded answers, model submission failures and other outcomes without changing any loss mask."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .measure import read, response_records
from .overlap import audited_groups


def counts(rows):
    values = defaultdict(Counter)
    for r in rows:
        grade, _, stop, _ = r["outcome"]
        n = sum(cell[0] for cell in r["bins"].values())
        nz = sum(cell[5] for cell in r["bins"].values())
        for key in (grade, "all"):
            values[key].update(
                responses=1,
                length_stop=int(stop == "length"),
                loss_tokens=n,
                nonzero_tokens=nz,
                reward_sum=r["reward"],
            )
    return values


def report(root, steps):
    """All rates use the same training wall time for a given arm and window."""
    launch = read(root / "resolved.yaml")["config"]
    assert steps == launch["skyrl"]["trainer"]["max_steps"]
    _, groups, _ = audited_groups(root, steps)
    phases = dict(all=[], warm=[])
    for i, batch in groups.items():
        snap = read(root / "trace" / f"train-{i}.json")
        metrics = read(root / "trace" / f"metrics-train-{i}.json")["metrics"]
        rows = list(response_records(snap, batch, i))
        c = counts(rows)
        assert c["all"]["loss_tokens"] == metrics["policy/trained_tokens"]
        seconds = metrics["timing/step"] - metrics["timing/step_wall/evaluation"]
        assert seconds > 0
        phases["all"].append((seconds, c))
        if i > 1:
            phases["warm"].append((seconds, c))

    out = dict(attempt=launch["run"]["attempt_id"])
    for phase, data in phases.items():
        duration = sum(sec for sec, _ in data)
        totals = defaultdict(Counter)
        for _, c in data:
            for grade, part in c.items():
                totals[grade].update(part)
        out[phase] = dict(
            seconds=duration,
            counts=totals,
            per_second={grade: {k: v / duration for k, v in counts.items()} for grade, counts in totals.items()},
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=2, action="append", required=True, metavar=("NAME", "ATTEMPT_DIR"))
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    data = {k: report(Path(root), args.steps) for k, root in args.arm}
    assert len(data) == len(args.arm)
    print(json.dumps(data, allow_nan=False, indent=2, sort_keys=True))
