# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Attribute late proof commits to queueing and response times. All times in seconds, no IDs exported."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median

from .measure import SAMPLES, pct
from .overlap import audited_groups


def timing(group, origin):
    """Use the last response to finish, which need not be the last to start. Include grading and retries."""
    assert len(group.timing) == SAMPLES
    start, end, _ = max(group.timing, key=lambda event: event[1])
    last = max(row[0] for row in group.timing)
    first = min(row[0] for row in group.timing)
    return dict(
        issued=group.issued - origin,
        first_start=first - origin,
        last_start=last - origin,
        start_spread=last - first,
        queued_to_last_start=last - group.issued,
        critical_start=start - origin,
        critical_duration=end - start,
        after_last_finish=group.commit - end,
        commit=group.commit - origin,
    )


def summarize(rows):
    result = {}
    for k in next(iter(rows.values())):
        values = [r[k] for r in rows.values()]
        result[k] = dict(min=min(values), median=median(values), p95=pct(values)["p95"], max=max(values))
    return dict(groups=len(rows), summary=result, last_to_commit=max(rows.values(), key=lambda x: x["commit"]))


def matched(a, b):
    both = sorted(a.keys() & b.keys())
    if not both:
        return dict(shared=0)
    deltas = {uid: {k: a[uid][k] - b[uid][k] for k in a[uid]} for uid in both}
    return dict(
        shared=len(both),
        median_delta={k: median(row[k] for row in deltas.values()) for k in deltas[both[0]]},
        a_committed_earlier=sum(row["commit"] < 0 for row in deltas.values()),
        same_last_to_commit=max(a, key=lambda u: a[u]["commit"]) == max(b, key=lambda u: b[u]["commit"]),
    )


def compare(arms):
    """Use disjoint 8-update windows of consumed proofs. Match shared IDs within each window separately."""
    seen = {}
    inputs = None
    for name, root in arms:
        assert name not in seen
        key, groups, published = audited_groups(Path(root), 16)
        if inputs is None:
            inputs = key
        assert key == inputs and key[2]["goedel"] == 6
        windows = {}
        for first in (1, 9):
            rows = {
                uid: timing(g, published[1])
                for i in range(first, first + 8)
                for uid, g in groups[i].items()
                if g.family == "goedel"
            }
            assert len(rows) == 48
            windows[f"{first}-{first + 7}"] = rows
        seen[name] = windows
    assert len(seen) >= 2
    return dict(
        seconds_from="initial weight publication",
        by_updates_consumed={
            name: {w: summarize(rows) for w, rows in windows.items()} for name, windows in seen.items()
        },
        pairs={
            f"{a}_minus_{b}": {w: matched(rows, seen[b][w]) for w, rows in seen[a].items()}
            for a, b in combinations(seen, 2)
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", nargs=2, action="append", required=True, metavar=("NAME", "ATTEMPT_DIR"))
    print(json.dumps(compare(parser.parse_args().arm), indent=2, sort_keys=True))
