# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check four private host receipts and summarize unprofiled cadence separately from traced windows."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

from .profile_submit import summary


def bounds(values):
    rows = list(values)
    if any(not math.isfinite(x) or x < 0 for x in rows):
        raise ValueError("Invalid rank timing")
    return dict(minimum=min(rows), median=median(rows), maximum=max(rows))


def checked_report(reports, fingerprint, arm):
    """Return rank-wise medians and extrema in microseconds without pooling disjoint traces."""
    tp = int(arm[2])
    if sorted(host["host"] for host in reports) != list(range(4)):
        raise ValueError("Expected four distinct hosts")
    if any(host["arm"] != arm or host["panel"] != fingerprint for host in reports):
        raise ValueError("Unmatched arm or panel")
    result = summary(reports, tp)
    workers = sorted((row for host in reports for row in host["gpu"]), key=lambda row: row["ep"])
    for row in workers:
        if row["marker_counts"]["mochi.forward"]["cpu"] != 10 or row["unprofiled_interval_us"]["n"] < 1:
            raise ValueError("Incomplete host annotations or missing cadence")
        if len(row["batch"]) != 10 or len(row["dispatch"]) != 10 or row["forwards_with_graph_launch"] != 6:
            raise ValueError("Missing profile steps or graph launches")
        if not math.isclose(sum(row["gpu_us"].values()), row["wall_us"], rel_tol=1e-8):
            raise ValueError("Timeline does not cover the rank window")
    labels = ("nvjet", "fused_moe_kernel", "ReduceScatter", "AllGather", "oneshotAllreduce")
    # These are inclusive sums over the retained names. They can overlap each other and exclude the long tail.
    partial = {
        label: bounds(
            sum(t for _, name, t in row["top_kernel_activity_us"] if label in name) / row["steps"] for row in workers
        )
        for label in labels
    }
    categories = sorted({k for row in workers for k in row["gpu_us"]})
    return dict(
        arm=arm,
        requests=Counter(n for row in workers for n in row["batch"]),
        dispatched=Counter(f"{mode}/{n}" for row in workers for mode, n in row["dispatch"]),
        active_us=bounds((r["wall_us"] - r["gpu_us"].get("idle", 0)) / r["steps"] for r in workers),
        category_us={label: bounds(r["gpu_us"].get(label, 0) / r["steps"] for r in workers) for label in categories},
        top_list_partial_inclusive_us=partial,
        unprofiled_interval_us=bounds(r["unprofiled_interval_us"]["median"] for r in workers),
        unprofiled_samples=sum(r["unprofiled_interval_us"]["n"] for r in workers),
        traced_interval_us=bounds(r["wall_us"] / r["steps"] for r in workers),
        idle_per_step_us=[r["gpu_us"].get("idle", 0) / r["steps"] for r in workers],
        forward_gpu_projections=bounds(r["marker_counts"]["mochi.forward"]["gpu"] for r in workers),
        graph_batch_range=bounds(n for r in workers for _, n in r["dispatch"]),
        **{
            key: value
            for key, value in result.items()
            if key
            not in (
                "rank_median_us_per_step",
                "pooled_gpu_shares",
                "worker_rank_median_us_per_step",
                "unprofiled_worker_rank_median_us",
            )
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("tp1", "tp2"))
    parser.add_argument("fingerprint")
    parser.add_argument("receipts", type=Path, nargs=4)
    args = parser.parse_args()
    report = checked_report([json.loads(p.read_bytes()) for p in args.receipts], args.fingerprint, args.arm)
    print(json.dumps(report, indent=2, allow_nan=False))
