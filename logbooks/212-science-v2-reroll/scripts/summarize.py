# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print the pilot's counts as JSON. No question, reasoning or answer text is printed.

Usage: summarize.py PAIRS.jsonl READER_LABELS.jsonl [READER_LABELS.jsonl ...]
"""

import json
import re
import statistics
import sys
from collections import defaultdict

from collect import TEACHERS

BAD = {"wrong", "likely_wrong"}
LEAK = re.compile("oververbosity", re.I)


def automatic(rows):
    """Counts for (thought, metrics) rows."""
    metrics = [m for _, m in rows]
    tokens = [m["tokens"] for m in metrics]
    return {
        "rows": len(rows),
        "median_tokens": int(statistics.median(tokens)),
        "longest_tokens": max(tokens),
        "recheck_screen": sum(m["recheck_screen"] for m in metrics),
        "loopdetect": sum(m["loopdetect"] is not None for m in metrics),
        "hit_token_cap": sum(m["capped"] for m in metrics),
        "empty_final": sum(m["empty_final"] for m in metrics),
        "mentions_oververbosity": sum(bool(LEAK.search(thought)) for thought, _ in rows),
    }


def read_pairs(ids, pairs, labels):
    """Counts over pairs. A pair counts if any of its readers gave the label."""

    def new(i):
        return pairs[i]["rerolls"][pairs[i]["primary"]]

    def ids_where(test):
        return {i for i in ids if any(test(label) for label in labels[i])}

    heavy = ids_where(lambda r: r["new_loop"] == "heavy")
    keep = ids_where(lambda r: r["keep_new"] == "yes")
    shorter = {i for i in ids if new(i)["metrics"]["tokens"] < pairs[i]["metrics"]["tokens"]}
    return {
        "pairs_read": len(ids),
        "original_loops_heavily": len(ids_where(lambda r: r["orig_loop"] == "heavy")),
        "new_loops_heavily": len(heavy),
        "reader_would_train_on_new": len(keep),
        "reader_would_train_on_new_without_oververbosity": sum(not LEAK.search(new(i)["thought"]) for i in keep),
        "new_wrong_or_likely_wrong": len(ids_where(lambda r: r["new_final"] in BAD)),
        "original_wrong_or_likely_wrong": len(ids_where(lambda r: r["orig_final"] in BAD)),
        "new_wrong_where_original_was_not": len(
            ids_where(lambda r: r["new_final"] in BAD and r["orig_final"] not in BAD)
        ),
        "new_is_shorter": len(shorter),
        "new_is_shorter_but_loops_heavily": len(shorter & heavy),
        "passed_recheck_screen_but_loops_heavily": sum(not new(i)["metrics"]["recheck_screen"] for i in heavy),
    }


def main():
    pairs = {r["pair_id"]: r for r in map(json.loads, open(sys.argv[1]))}
    labels = defaultdict(list)
    for path in sys.argv[2:]:
        for row in map(json.loads, open(path)):
            labels[row["pair_id"]].append(row)

    summary = {"automatic_checks": {}, "hand_read": {}}
    for group in ("looping", "control"):
        rows = [r for r in pairs.values() if r["group"] == group]
        table = {"original": automatic([(r["thought"], r["metrics"]) for r in rows])}
        for teacher in TEACHERS:
            new = [r["rerolls"][teacher] for r in rows if teacher in r["rerolls"]]
            if new:
                table[teacher] = automatic([(v["thought"], v["metrics"]) for v in new])
        summary["automatic_checks"][group] = table
    for teacher in TEACHERS:
        summary["hand_read"][teacher] = read_pairs(
            [i for i in labels if pairs[i]["primary"] == teacher], pairs, labels
        )
    summary["hand_read"]["total"] = read_pairs(list(labels), pairs, labels)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
