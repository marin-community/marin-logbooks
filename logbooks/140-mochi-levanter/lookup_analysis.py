# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile the 36 CPU lookup aggregates with the independent DS2 round counters."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from .lookup_diagnostic import PANEL_SHA
from .lookup_simulate import COUNT_KEYS, Variant, report


def compare(rows, ds2):
    """Return lookup yields and break-even mean round cost ratios against the DS2 proxy."""
    counts = {}
    populations = {"all": (128, 684645), "capped": (28, 458752), "other": (100, 225893)}
    for row in rows:
        group = row["bucket"]
        key = (Variant(row["variant"]), row["k"], group)
        if key in counts or not 1 <= key[1] <= 4 or (row["sequences"], row["emitted"]) != populations[group]:
            raise ValueError("Unexpected lookup row")
        tally = Counter({name: row[name] for name in COUNT_KEYS})
        if any(type(n) is not int or n < 0 for n in tally.values()):
            raise ValueError("Invalid lookup count")
        for name, value in report(tally).items():
            if row[name] != value:
                raise ValueError("Invalid derived metric")
        counts[key] = tally
    if len(counts) != 36:
        raise ValueError("Missing lookup rows")
    if ds2["panel"] != PANEL_SHA or ds2["arm"] != "tp1ds2":
        raise ValueError("Expected DS2 on the matched fixed-length panel")
    counters = ds2["counters"]
    rounds = counters["vllm:spec_decode_num_drafts_total"]
    accepted = counters["vllm:spec_decode_num_accepted_tokens_total"]
    if not (
        0 < rounds
        and 0 <= accepted <= rounds * 2 == counters["vllm:spec_decode_num_draft_tokens_total"]
        and counters["vllm:generation_tokens_total"] == 684645
        and math.isclose(ds2["summary"]["accepted_per_draft"], accepted / rounds)
    ):
        raise ValueError("DS2 receipt is inconsistent")
    proxy = 1 + accepted / rounds
    result = []
    for variant in Variant:
        for k in range(1, 5):
            if counts[variant, k, "all"] != counts[variant, k, "capped"] + counts[variant, k, "other"]:
                raise ValueError("Lookup stratification mismatch")
            data = {b: report(counts[variant, k, b])["emitted_per_round"] for b in populations}
            result.append(dict(variant=variant, k=k, **data, max_round_cost_ratio=data["all"] / proxy))
    return dict(ds2_proxy=proxy, lookup=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lookup", type=Path, help="JSON array of the LOOKUP_RESULT dictionaries")
    parser.add_argument("ds2", type=Path, help="Private fixed-work DS2 timing receipt")
    args = parser.parse_args()
    print(
        json.dumps(
            compare(json.loads(args.lookup.read_bytes()), json.loads(args.ds2.read_bytes())), indent=2, allow_nan=False
        )
    )
