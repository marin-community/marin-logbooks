# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Separate measured clashes from default fallback and score shortcut baselines."""
import gzip
import json
import sys
from collections import Counter, defaultdict


def audit(path):
    totals = defaultdict(Counter)
    owners = defaultdict(Counter)
    pages = defaultdict(set)
    structures = defaultdict(set)
    with gzip.open(path) as stream:
        for line in stream:
            row = json.loads(line)
            group = "markup" if row["html_id"] else "selector"
            key = group, row["split"]
            counts = totals[key]
            case = row["case"]
            owners[key][row["repo"]] += 1
            pages[key].add(row["page"])
            counts["pairs"] += 1
            structures[key].add(
                (tuple(case["props"]), tuple(case["initial"]), *(tuple(e["answer"]) for e in case["edits"]))
            )
            genuine = []
            wins = []
            for i, edit in enumerate(case["edits"]):
                assert edit["answer"][1 - i] == case["initial"][1 - i]
                assert edit["answer"][i] != case["initial"][i]
                genuine.append(edit["competes"] and edit["answer"][i] != case["empty"][i])
                wins.append(edit["earlier"] and genuine[-1])
            counts["ua_both"] += int(
                not any(edit["answer"][i] != case["empty"][i] for i, edit in enumerate(case["edits"]))
            )
            counts["nondefault_conflict"] += int(any(genuine))
            counts["earlier"] += int(any(wins))
            counts["compound"] += case["edits"][0]["rule"] == case["edits"][1]["rule"]
    for key, counts in totals.items():
        print(key, len(owners[key]), len(pages[key]), len(structures[key]), max(owners[key].values()), dict(counts))


if __name__ == "__main__":
    audit(sys.argv[1])
