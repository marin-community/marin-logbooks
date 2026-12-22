# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Turn calibration measurements into a per-region replica plan for the teacher fleets.

PLAN step 2: replica counts inside a region are proportional to each teacher's outstanding output tokens
divided by its measured tokens per second per node, subject to the region's node budget. This script does
that arithmetic and prints the plan plus the wall-clock time it implies.

Input is the calibration report as JSON, one entry per teacher::

    {
      "deepseek": {"tps_per_node": 2100.0, "nodes_per_replica": 1, "output_tokens": 8.9e9,
                   "region": "cw-rno2a"},
      ...
    }

Example::

    uv run python plan_replicas.py --calibration calib.json \
        --nodes rno2a=40 --nodes 02a=32 --nodes west-01a=39
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass

REGION_ALIASES = {"rno2a": "cw-rno2a", "02a": "cw-us-east-02a", "west-01a": "cw-us-west-01a", "west": "cw-us-west-01a"}


@dataclass(frozen=True)
class Teacher:
    name: str
    region: str
    tps_per_node: float
    nodes_per_replica: int
    output_tokens: float

    @property
    def node_share(self) -> float:
        """Relative claim on its region's nodes: tokens per second per node, inverted."""
        return self.output_tokens / (self.tps_per_node * self.nodes_per_replica)


def _parse_pairs(values: list[str], *, cast) -> dict[str, object]:
    out: dict[str, object] = {}
    for value in values:
        key, _, raw = value.partition("=")
        if not key or not raw:
            raise ValueError(f"expected KEY=VALUE, got {value!r}")
        out[REGION_ALIASES.get(key.strip(), key.strip())] = cast(raw)
    return out


def plan(teachers: list[Teacher], node_budget: dict[str, int], target_hours: float | None) -> dict[str, object]:
    """Allocate each region's nodes across its teachers in proportion to their outstanding work."""
    by_region: dict[str, list[Teacher]] = {}
    for teacher in teachers:
        by_region.setdefault(teacher.region, []).append(teacher)
    rows = []
    for region, members in sorted(by_region.items()):
        budget = node_budget.get(region, 0)
        capacity_replicas = budget // min(members, key=lambda t: t.nodes_per_replica).nodes_per_replica
        # One replica per teacher first, then the rest by share, then trim to the node budget.
        replicas = {teacher.name: 1 for teacher in members}
        nodes = sum(teacher.nodes_per_replica for teacher in members)
        extra_nodes = budget - nodes
        if extra_nodes > 0:
            share_total = sum(teacher.node_share for teacher in members)
            for teacher in members:
                extra = math.floor(extra_nodes * (teacher.node_share / share_total) / teacher.nodes_per_replica)
                replicas[teacher.name] += extra
                nodes += extra * teacher.nodes_per_replica
        for teacher in sorted(members, key=lambda t: -t.node_share):
            while nodes + teacher.nodes_per_replica <= budget:
                replicas[teacher.name] += 1
                nodes += teacher.nodes_per_replica
        for teacher in members:
            count = replicas[teacher.name]
            tps = teacher.tps_per_node * teacher.nodes_per_replica * count
            hours = teacher.output_tokens / tps / 3600 if tps else math.inf
            rows.append(
                {
                    "teacher": teacher.name,
                    "region": region,
                    "replicas": count,
                    "nodes_per_replica": teacher.nodes_per_replica,
                    "nodes": count * teacher.nodes_per_replica,
                    "aggregate_tps": round(tps, 1),
                    "hours_for_assignment": None if hours == math.inf else round(hours, 1),
                    "region_node_budget": budget,
                    "region_capacity_replicas_of_smallest": capacity_replicas,
                }
            )
    slowest = max((row["hours_for_assignment"] or 0 for row in rows), default=0)
    return {"rows": rows, "implied_wall_hours": slowest, "target_hours": target_hours}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", required=True, help="JSON written from the calibration report")
    parser.add_argument("--nodes", action="append", default=[], help="region=NODE_BUDGET, repeatable")
    parser.add_argument("--target-hours", type=float, default=None, help="report only: planned wall clock")
    parser.add_argument(
        "--tasks-per-teacher",
        type=float,
        default=None,
        help="task count every teacher serves (cross product); fills output_tokens when a spec omits it",
    )
    parser.add_argument(
        "--mean-output-tokens", type=float, default=None, help="measured mean completion length per rollout"
    )
    parser.add_argument("--json", action="store_true", help="print the plan as JSON")
    args = parser.parse_args()

    with open(args.calibration) as handle:
        raw = json.load(handle)
    if args.mean_output_tokens is not None and args.tasks_per_teacher is None:
        raise SystemExit("--mean-output-tokens needs --tasks-per-teacher")
    assigned = None
    if args.tasks_per_teacher is not None and args.mean_output_tokens is not None:
        assigned = args.tasks_per_teacher * args.mean_output_tokens
    teachers = [
        Teacher(
            name=name,
            region=REGION_ALIASES.get(spec.get("region", ""), spec["region"]),
            tps_per_node=float(spec["tps_per_node"]),
            nodes_per_replica=int(spec["nodes_per_replica"]),
            output_tokens=float(spec.get("output_tokens", assigned if assigned is not None else 0.0)),
        )
        for name, spec in raw.items()
    ]
    if not teachers:
        raise SystemExit("calibration report is empty")
    budget = {region: int(count) for region, count in _parse_pairs(args.nodes, cast=int).items()}
    result = plan(teachers, budget, args.target_hours)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"{'teacher':12s} {'region':16s} {'replicas':>8s} {'nodes':>6s} {'tok/s':>10s} {'hours':>7s}")
    for row in result["rows"]:
        print(
            f"{row['teacher']:12s} {row['region']:16s} {row['replicas']:8d} {row['nodes']:6d} "
            f"{row['aggregate_tps']:10.0f} {row['hours_for_assignment']:7.1f}"
        )
    print(f"implied wall clock: {result['implied_wall_hours']:.1f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
