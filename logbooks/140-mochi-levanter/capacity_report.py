# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile single-window capacity receipts and project learner duty at fixed control timings."""

import argparse
import json
import math
from itertools import pairwise
from pathlib import Path

from .length_budget import PANEL

# Archive control, warm updates 2 through 20, excluding evaluation.
TRAINED = 25971596
UPDATE = 268.5549945831299
SYNC = 95.00711525930092
NO_WAIT = 2139.788610726595 - 1685.2012548134662
ORDER = "a705fa9b55761be862787cd5782e1d6a7a31b4eced32385d30548e9f46dc3ae6"


def projection(engines, rate, sync_scale):
    """Assume generation fully overlaps all work except the measured sync pause."""
    sync = SYNC * sync_scale
    no_wait = NO_WAIT - SYNC + sync
    required = TRAINED / engines / (2 * UPDATE - sync)
    estimates = []
    for useful in (1.0, 0.9, 0.8):
        generation = TRAINED / (engines * rate * useful)
        wall = max(no_wait, sync + generation)
        estimates.append(
            dict(
                useful=useful,
                duty=UPDATE / wall,
                margin_per_update=(2 * UPDATE - wall) / 19,
                trained_per_gpu_hour=3600 * TRAINED / wall / (64 + engines * 16),
            )
        )
    return dict(sync_seconds=sync, required=required, useful_fraction_required=required / rate, scenarios=estimates)


def check_interval(stats, start, end):
    """Require timing and count agreement with both boundaries."""
    for key, value in [
        ("generated", "generated"),
        ("http_completions", "completed"),
        ("starts", "issued"),
        ("http_tokens_from_completions", "http_output"),
        ("preemptions", "preemptions"),
    ]:
        if stats[key] != end[value] - start[value]:
            raise ValueError(f"Boundary disagreement for {key}")
    seconds = end["elapsed"] - start["elapsed"]
    if not (
        0 < seconds
        and math.isclose(stats["seconds"], seconds)
        and math.isclose(stats["output_per_second"], stats["generated"] / seconds)
    ):
        raise ValueError("Interval timing disagreement")


def examine(report):
    """Check one engine's fixed-tape run from lead-in through drain."""
    arm = report["arm"]
    n = int(report["window"])
    if n not in (85, 128, 192) or arm not in ("tp1", "tp1ds2"):
        raise ValueError("Expected a single capacity window")
    if (report["panel"], report["order_sha256"], report["order_seed"], report["http_seed"]) != (
        PANEL,
        ORDER,
        20261214,
        3000,
    ):
        raise ValueError("Unexpected panel, seeds or tape permutation")
    if report["length_bounds"] != [2048, 8192, 16384] or report["panel_length_bins"] != [62, 34, 4, 28]:
        raise ValueError("Unmatched workload")
    s = report["summary"]
    (p,) = report["phases"]
    if not (s["concurrency"] == [n] and p["concurrency"] == n and s["errors"] == p["errors"] == 0):
        raise ValueError("Wrong shape or request failures")
    complete = s["complete_run"]
    warm = p["warm"]
    measured = p["sustained"]
    if warm["generated"] < 684645 or warm["starts"] < 128 or warm["seconds"] < 120 or measured["generated"] < 684645:
        raise ValueError("Incomplete lead-in or measurement")
    if not (
        complete["preemptions"] == 0
        and complete["generated"]
        == complete["http_tokens_from_completions"]
        == warm["generated"] + measured["generated"] + s["drain_tokens"]
        and complete["http_completions"] == complete["starts"] == warm["starts"] + measured["starts"]
        and complete["prefill"] > 0
        and math.isclose(complete["seconds"], warm["seconds"] + measured["seconds"] + s["drain_seconds"])
    ):
        raise ValueError("Drain, request or counter reconciliation failed")
    if arm == "tp1":
        if "drafts" in measured or "drafts" in complete:
            raise ValueError("Unexpected draft traffic")
    elif 2 * complete["drafts"] != complete["proposed"] or measured["drafts"] <= 0:
        raise ValueError("Missing DS2 verifier counts")
    if (
        len(p["per_engine"]) != 16
        or any(e["generated"] <= 0 for e in p["per_engine"])
        or sum(e["generated"] for e in p["per_engine"]) != measured["generated"]
    ):
        raise ValueError("Missing engine traffic")
    timeline = p["timeline"]
    if any(t["issued"] - t["completed"] != n or sum(t["active_bins"]) != n or t["preemptions"] for t in timeline):
        raise ValueError("Incomplete client concurrency or preemption")
    if any(a["elapsed"] >= b["elapsed"] or a["generated"] > b["generated"] for a, b in pairwise(timeline)):
        raise ValueError("Non-monotonic timeline")
    edges = p["boundaries"]
    if (
        len(p["blocks"]) != 4
        or len(edges) != 5
        or edges[0] != 0
        or edges[-1] != len(timeline) - 1
        or timeline[0]["elapsed"] != 0
    ):
        raise ValueError("Missing blocks")
    for (a, b), block in zip(pairwise(edges), p["blocks"], strict=True):
        check_interval(block, timeline[a], timeline[b])
    check_interval(measured, timeline[0], timeline[-1])
    (rate,) = s["output_per_second"]
    if not (
        s["output_tokens"] == [measured["generated"]]
        and math.isclose(rate, measured["output_per_second"])
        and sum(b["generated"] for b in p["blocks"]) == measured["generated"]
        and math.isclose(rate, measured["generated"] / sum(b["seconds"] for b in p["blocks"]))
    ):
        raise ValueError("Inconsistent output rate")
    if not (
        math.isclose(measured["seconds"], s["sustained_seconds"][0])
        and report["deadline_margin"] > 0
        and timeline[0]["generated"] == warm["generated"]
        and timeline[0]["issued"] == warm["starts"]
        and timeline[-1]["issued"] == complete["starts"]
        and complete["prefill"] >= warm["prefill"] + measured["prefill"]
        and math.isclose(complete["generated"] / complete["seconds"], complete["output_per_second"])
    ):
        raise ValueError("Lead-in or full-run timing disagreement")

    def average(read):
        return (
            sum((b["elapsed"] - a["elapsed"]) * (read(a) + read(b)) / 2 for a, b in pairwise(timeline))
            / measured["seconds"]
        )

    if not (
        math.isclose(s["mean_running"][0], average(lambda t: t["running"]))
        and math.isclose(p["gauges"]["waiting"]["mean"], average(lambda t: t["waiting"]))
        and math.isclose(p["gauges"]["response_length_bins"][-1]["mean"], average(lambda t: t["active_bins"][-1]))
        and math.isclose(max(t["kv_peak"] for t in timeline), s["max_kv"][0])
    ):
        raise ValueError("Gauge summaries do not match the timeline")
    partial = [t["generated"] - t["http_output"] for t in (timeline[0], timeline[-1])]
    if (
        partial != p["unreturned_tokens_at_edges"]
        or measured["generated"] != measured["http_tokens_from_completions"] + partial[1] - partial[0]
    ):
        raise ValueError("Partial responses do not reconcile")
    return dict(
        clients=n,
        rate=rate,
        per_client=rate / n,
        warm_seconds=warm["seconds"],
        measured=measured,
        drain_seconds=s["drain_seconds"],
        drain_tokens=s["drain_tokens"],
        remaining=report["deadline_margin"],
        complete=complete,
        partial=partial,
        blocks=[b["output_per_second"] for b in p["blocks"]],
        second_over_first=p["second_over_first_half"],
        running=s["mean_running"][0],
        waiting=p["gauges"]["waiting"]["mean"],
        max_kv=s["max_kv"][0],
        active_at_cap=p["gauges"]["response_length_bins"][-1]["mean"],
        greedy_check=report["check"],
        active_cap_fraction=p["gauges"]["response_length_bins"][-1]["mean"] / n,
        fleets={e: projection(e, rate, 1.0) for e in (8, 12)},
        slower_sync={e: projection(e, rate, 1.25) for e in (8, 12)},
    )


def compare(receipts):
    """Project matched and nearly matched total client counts at eight and twelve replicas."""
    if len({r["arm"] for r in receipts}) != 1:
        raise ValueError("Use one decoder arm")
    windows = {int(r["window"]): examine(r) for r in receipts}
    if len(windows) != len(receipts):
        raise ValueError("Duplicate client window")
    ratios = {}
    for low, high in ((85, 128), (128, 192)):
        if low in windows and high in windows:
            ratios[f"12x{low}_over_8x{high}"] = 1.5 * windows[low]["rate"] / windows[high]["rate"]
    return dict(windows=windows, projected_output_ratios=ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipts", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(compare([json.loads(path.read_bytes()) for path in args.receipts]), indent=2, allow_nan=False))
