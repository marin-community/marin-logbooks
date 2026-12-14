# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare the training rows selected by rolling admission on the same ordered input."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import yaml

from .measure import audit_events, pct, read


def audited_groups(root, steps):
    config = yaml.safe_load((root / "resolved.yaml").read_bytes())["config"]
    data = config["inputs"]["train_data"]
    identity = [(d["identity"], d["uri"], d["relative_path"]) for d in data]
    buf = config["skyrl"]["trainer"]["rollout_buffer"]
    snapshots = []
    for i in range(1, steps + 1):
        snapshots.append(read(root / "trace" / f"train-{i}.json"))
        drain = root / "trace" / f"drain-{i}.json"
        if drain.is_file():
            snapshots.append(read(drain))
    _, groups, published, _ = audit_events(
        snapshots, buf["groups_per_family"], buf["dispatch_batches"], buf["max_staleness_steps"]
    )
    assert sorted(groups) == list(range(1, steps + 1))
    return (identity, config["run"]["seed"], buf["groups_per_family"]), groups, published


def selected(root, steps):
    inputs, groups, _ = audited_groups(root, steps)
    by_family = defaultdict(dict)
    for i, batch in groups.items():
        for uid, g in batch.items():
            # Dataset UIDs are row indices. These short comparisons never repeat a training row.
            assert uid not in by_family[g.family]
            by_family[g.family][uid] = (i, g.positions)
    return inputs, by_family


def shared(a, b):
    assert len(a) == len(b) > 0
    both = a.keys() & b.keys()
    shifts = Counter(abs(a[k][0] - b[k][0]) for k in both)

    def positions(rows):
        return dict(shared=sum(rows[k][1] for k in both), exclusive=sum(rows[k][1] for k in rows.keys() - both))

    return dict(
        per_arm=len(a),
        shared=len(both),
        exclusive_per_arm=len(a) - len(both),
        same_update=shifts[0],
        absolute_step_difference=pct(shifts.elements()),
        first_positions=positions(a),
        second_positions=positions(b),
    )


def compare(arms, steps):
    pairs = {}
    seen = {}
    inputs = None
    for name, root in arms:
        assert name not in seen
        key, arm = selected(Path(root), steps)
        if inputs is None:
            inputs = key
        assert inputs == key
        seen[name] = arm
    for a, b in combinations(seen, 2):
        pairs[f"{a}_vs_{b}"] = {k: shared(seen[a][k], seen[b][k]) for k in sorted(seen[a])}
    assert pairs
    return dict(through=steps, inputs=[d[0] for d in inputs[0]], seed=inputs[1], pairs=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=2, action="append", required=True, metavar=("NAME", "ATTEMPT_DIR"))
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.arm, args.steps), indent=2, sort_keys=True))
