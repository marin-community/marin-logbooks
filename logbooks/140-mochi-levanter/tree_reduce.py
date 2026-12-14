# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Only aggregate counts and numerical moments cross process or storage boundaries."""

from collections import Counter, defaultdict

import numpy as np

FACTORS = (0.6, 0.8, 1.0, 1.2, 1.5)
STRIDE = 64
WIDTH = 4
SEED_BASE = 3000
GROUP_SIZE = 8
GROUPS = 16


def add_round(row, stats):
    """Reduce one compact observation after all HTTP requests have completed."""
    accepted = int(row[0])
    if not 0 <= accepted <= WIDTH or not np.isfinite(row).all():
        raise ValueError("Invalid sampled distribution")
    stats["rounds"] += 1
    stats[f"accepted_{accepted}"] += 1
    # A separate paired counterfactual at each fork depth. Each loses the fourth proposal.
    for d in range(1, WIDTH):
        gain = (row[2 + d] if accepted == d - 1 else 0.0) - (accepted == WIDTH)
        stats[f"gain_{d}"] += float(gain)
    # On a two-token chain, two extra leaves can cover the two disjoint rejection events.
    recovered = row[3 + accepted] if accepted < 2 else 0.0
    stats["root_pair_vs_two"] += float(row[3] if accepted == 0 else 0.0) - (accepted >= 2)
    stats["two_leaves_vs_four"] += float(recovered) - max(0, accepted - 2)
    for i in range(min(accepted + 1, WIDTH)):
        stats[f"reached_{i + 1}"] += 1
        stats[f"support_{i + 1}"] += float(row[6 + i])
        for j, factor in enumerate(FACTORS):
            stats[f"overlap_{i + 1}_{factor}"] += float(row[10 + i * len(FACTORS) + j])


def reduce_rows(entries):
    totals = Counter()
    groups = defaultdict(Counter)
    occupancy = defaultdict(Counter)
    skipped = Counter()
    for (group, decode, scheduled, cap), row in entries:
        if row[1] < 1:
            raise ValueError("Observed decode before first generated token")
        if cap - row[1] < WIDTH + 1:
            skipped["cap"] += 1
        elif not row[2]:
            skipped["placeholder"] += 1
        else:
            add_round(row, totals)
            add_round(row, groups[str(group)])
            add_round(row, occupancy[f"{decode}/{scheduled}"])
    return dict(totals=totals, groups=dict(groups), occupancy=dict(occupancy), skipped=skipped)


def rates(counts):
    n = counts["rounds"]
    acceptance = [counts[f"accepted_{a}"] for a in range(WIDTH + 1)]
    if n <= 0 or sum(acceptance) != n:
        raise ValueError("Incomplete accepted-depth histogram")
    yield_per_round = 1 + sum(a * v for a, v in enumerate(acceptance)) / n
    gains = [counts[f"gain_{d}"] / n for d in range(1, WIDTH)]
    positions = []
    for d in range(1, WIDTH + 1):
        k = counts[f"reached_{d}"]
        if k != sum(acceptance[d - 1 :]):
            raise ValueError("Incoherent reach counts")
        if not k:
            positions.append(dict(reached=0))
            continue
        positions.append(
            dict(
                reached=k,
                observed=sum(acceptance[d:]) / k,
                support=counts[f"support_{d}"] / k,
                overlap={str(f): counts[f"overlap_{d}_{f}"] / k for f in FACTORS},
            )
        )
    return dict(
        rounds=n,
        accepted_histogram=acceptance,
        emitted=yield_per_round,
        gain=gains,
        root_pair_vs_two=counts["root_pair_vs_two"] / n,
        two_leaves_vs_four=counts["two_leaves_vs_four"] / n,
        max_round_cost_ratio=[1 + g / yield_per_round for g in gains],
        positions=positions,
    )


def summarize(hosts):
    """Merge rank receipts, then resample whole prompt groups for exploratory paired intervals."""
    ranks = [rank for host in hosts for rank in host]
    if sorted(r["ep"] for r in ranks) != list(range(16)):
        raise ValueError("Missing or duplicate EP rank")
    groups = defaultdict(Counter)
    occupancy = defaultdict(Counter)
    total = Counter()
    skipped = Counter()
    for rank in ranks:
        total.update(rank["totals"])
        skipped.update(rank["skipped"])
        for k, v in rank["groups"].items():
            groups[k].update(v)
        for k, v in rank["occupancy"].items():
            occupancy[k].update(v)
    if sum(c["rounds"] for c in groups.values()) != total["rounds"]:
        raise ValueError("Missing group contributions")
    result = rates(total)
    samples = np.random.default_rng(87201).integers(0, GROUPS, size=(4000, GROUPS))

    def interval(key, denominator, baseline=None):
        values = np.array(
            [
                (groups[str(i)][key] - (groups[str(i)][baseline] if baseline else 0), groups[str(i)][denominator])
                for i in range(GROUPS)
            ]
        )
        num, den = values[samples].sum(axis=1).T
        return np.quantile(num[den > 0] / den[den > 0], [0.025, 0.975]).tolist() if den.any() else None

    result.update(
        stride=STRIDE,
        skipped=dict(skipped),
        groups_observed=len(groups),
        root_pair_vs_two_ci=interval("root_pair_vs_two", "rounds"),
        two_leaves_vs_four_ci=interval("two_leaves_vs_four", "rounds"),
        gain_ci=[interval(f"gain_{d}", "rounds") for d in range(1, WIDTH)],
        overlap_change_ci=[
            {str(f): interval(f"overlap_{d}_{f}", f"reached_{d}", f"overlap_{d}_1.0") for f in FACTORS}
            for d in range(1, WIDTH + 1)
        ],
        by_local_decode_and_scheduled={k: rates(v) for k, v in occupancy.items()},
        max_rank_gpu_ms=max(r["gpu_ms"] for r in ranks),
        total_gpu_ms=sum(r["gpu_ms"] for r in ranks),
        max_rank_cpu_ms=max(r["cpu_ms"] for r in ranks),
    )
    return result
