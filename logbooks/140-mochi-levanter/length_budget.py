# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read private Mochi receipts locally and print aggregate capacity and overlap diagnostics."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import tree_reduce

PANEL = "475d21280e6f1f48a68587b4d5d1d92c92a83f38913303fd2871418b2c90f7e4"
LENGTHS = "04c955a3f116c44ba4aaeee53a10d675884f1f08f2374ea96698e1d611563e82"
CAP = 16384
RECIPE_LIMIT = 8192
# Control update and synchronization sums for warm updates 2 through 20.
PERIOD = 2 * 268.5549945831299 / 19
AVAILABLE = PERIOD - 95.00711525930092 / 19
GROUPS_PER_UPDATE = 32
SLOTS = 128
BUDGET = SLOTS / GROUPS_PER_UPDATE * AVAILABLE


def panel_lengths(path: Path) -> list[dict]:
    """Accept the original frozen panel or its ordered prompt and response lengths."""
    data = path.read_bytes()
    rows = json.loads(data)
    if hashlib.sha256(data).hexdigest() == PANEL:
        rows = [dict(prompt_length=len(row["prompt"]), lengths=row["lengths"]) for row in rows]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if digest != LENGTHS:
        raise ValueError("Panel length fingerprint mismatch")
    return rows


def exposure(rows: list[dict]) -> dict:
    """Summarize forced lengths including their one-based absolute output positions."""
    lengths = [n for row in rows for n in row["lengths"]]
    longest = [max(row["lengths"]) for row in rows]
    beyond = sum(max(0, n - max(0, RECIPE_LIMIT - row["prompt_length"])) for row in rows for n in row["lengths"])
    return dict(
        outputs=sum(lengths),
        responses=len(lengths),
        responses_at_cap=lengths.count(CAP),
        groups_with_cap=longest.count(CAP),
        capped_output_share=CAP * lengths.count(CAP) / sum(lengths),
        positions_beyond_limit=beyond,
        share_beyond_limit=beyond / sum(lengths),
        period=PERIOD,
        available=AVAILABLE,
        four_intervals=BUDGET,
        required_tokens_per_second=dict(
            mean=mean(lengths) / BUDGET, group_max=mean(longest) / BUDGET, capped=CAP / BUDGET
        ),
    )


def inventory(receipt: dict, rows: list[dict]) -> dict:
    """Estimate mean group and trajectory inventory at the target throughput."""
    elapsed = receipt["times"]
    summary = receipt["summary"]
    lengths = [n for row in rows for n in row["lengths"]]
    if receipt["panel"] != PANEL or summary["output_tokens"] != sum(lengths):
        raise ValueError("Timing receipt has the wrong panel")
    if len(elapsed) != len(lengths) or any(not 0 < t < math.inf for t in elapsed):
        raise ValueError("Missing or invalid elapsed times")
    size = tree_reduce.GROUP_SIZE
    slowest = [max(elapsed[i : i + size]) for i in range(0, len(elapsed), size)]
    if not math.isclose(max(elapsed), summary["makespan"]) or not math.isclose(median(slowest), summary["group_p50"]):
        raise ValueError("Timing summary and group order disagree")
    caps = [n / t for n, t in zip(lengths, elapsed, strict=True) if n == CAP]
    return dict(
        arm=receipt["arm"],
        longest_intervals=max(elapsed) / AVAILABLE,
        groups_over_four=sum(t > BUDGET for t in slowest),
        mean_group_seconds=mean(slowest),
        mean_request_seconds=mean(elapsed),
        leased_groups=GROUPS_PER_UPDATE * mean(slowest) / AVAILABLE,
        active_requests=GROUPS_PER_UPDATE * size * mean(elapsed) / AVAILABLE,
        active_fraction=sum(elapsed) / (size * sum(slowest)),
        capped_tokens_per_second=[min(caps), mean(caps), max(caps)],
    )


def branch_yields(counts: Counter) -> dict:
    """Price one extra verification node on a two-token primary chain, holding visited states fixed."""
    stats = tree_reduce.rates(counts)
    n = stats["rounds"]
    hist = stats["accepted_histogram"]
    root = stats["positions"][0]
    # gain_1 already charges a lost fourth token on fully accepted rounds. Undo this charge.
    sibling = (counts["gain_1"] + hist[4]) / n
    return dict(
        rounds=n,
        chain_two=1 + (sum(hist[1:]) + sum(hist[2:])) / n,
        third=sum(hist[3:]) / n,
        sibling=sibling,
        root_overlap=root["overlap"]["1.0"],
        root_support=root["support"],
    )


def tree_groups(path: Path, rows: list[dict]) -> dict:
    """Check 16 EP ranks and aggregate sampled rounds by the forced lengths in each group."""
    verify = json.loads(path.read_bytes())
    if verify["panel"] != PANEL or verify["arm"] != "tp1ds4":
        raise ValueError("Expected the matched DS4 probe")
    hosts = [json.loads(path.with_name(f"{path.stem}-host-{i}.json").read_bytes()) for i in range(4)]
    report = tree_reduce.summarize(hosts)
    if report["accepted_histogram"] != verify["probe"]["accepted_histogram"] or report["groups_observed"] != len(rows):
        raise ValueError("Inconsistent DS4 host receipts")
    groups = [Counter() for _ in rows]
    for host in hosts:
        for worker in host:
            for key, counts in worker["groups"].items():
                if not 0 <= int(key) < len(rows):
                    raise ValueError("Invalid group ordinal")
                groups[int(key)].update(counts)
    result = {}
    for label in ("all", "all_cap", "mixed", "below_cap"):
        combined = Counter()
        outputs = 0
        n = 0
        for row, counts in zip(rows, groups, strict=True):
            lens = row["lengths"]
            kind = "all_cap" if min(lens) == CAP else "mixed" if max(lens) == CAP else "below_cap"
            if label in ("all", kind):
                combined.update(counts)
                outputs += sum(lens)
                n += 1
        result[label] = dict(groups=n, outputs=outputs, **branch_yields(combined))
    # Pair the sibling and third-token contrasts within each prompt group.
    results = [branch_yields(group) for group in groups]
    draws = np.random.default_rng(87201).integers(0, len(groups), size=(4000, len(groups)))
    rounds = np.array([row["rounds"] for row in results])
    delta = np.array([row["sibling"] - row["third"] for row in results])
    sampled = (delta * rounds)[draws].sum(axis=1) / rounds[draws].sum(axis=1)
    result["all"]["sibling_minus_third_ci"] = np.quantile(sampled, [0.025, 0.975]).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("timings", type=Path, nargs="+")
    parser.add_argument("--tree", type=Path, help="DS4 summary next to the four host receipts")
    args = parser.parse_args()
    rows = panel_lengths(args.panel)
    result = dict(
        panel=exposure(rows), timings=[inventory(json.loads(path.read_bytes()), rows) for path in args.timings]
    )
    if args.tree:
        result["probe"] = tree_groups(args.tree, rows)
    print(json.dumps(result, indent=2, allow_nan=False))
