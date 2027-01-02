# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Select natural long-context seed records from the regional Datakit census."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256

from p1_datakit_long_merge import LENGTHS, sample_text
from rigging.filesystem.storage_path import StoragePath

PER_SOURCE_AND_TIER = 12


def shortlist(
    census: StoragePath,
    *,
    per_source: int = PER_SOURCE_AND_TIER,
    target_lengths: tuple[int, ...] = LENGTHS,
    excluded_ids: frozenset[str] = frozenset(),
) -> list[dict]:
    receipt = json.loads((census / "receipt.json").read_text())
    parts = sorted((census / "parts/*.json").glob(), key=str)
    distinct = {}
    for path in parts:
        part = json.loads(path.read_text())
        for row in part["eligible"]:
            prior = distinct.get(row["seed_id"])
            if prior is None or prior["tokens"] < row["tokens"]:
                distinct[row["seed_id"]] = row
    expected = receipt["distinct_at_length"][str(LENGTHS[0])]
    if len(distinct) != expected:
        raise ValueError("The public-domain source census changed after the distinct-count receipt")
    by_source = defaultdict(list)
    for row in distinct.values():
        by_source[row["source"]].append(row)
    selected = []
    chosen = set(excluded_ids)
    for source, rows in sorted(by_source.items()):
        ordered = sorted(rows, key=lambda row: sha256(("188-long:" + row["seed_id"]).encode()).digest())
        for target in reversed(target_lengths):
            quota = [
                row for row in ordered if row["tokens"] >= target and row["seed_id"] not in chosen
            ][:per_source]
            if len(quota) != per_source:
                raise ValueError(f"Source {source} lacks distinct records at {target} tokens")
            chosen.update(row["seed_id"] for row in quota)
            selected.extend({**row, "target_tokens": target} for row in quota)
    return sample_text(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("census", type=StoragePath)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    samples = shortlist(args.census)
    receipt = Counter((row["source"], row["target_tokens"]) for row in samples)
    (args.output / "candidate-documents.json").write_text(json.dumps(samples, ensure_ascii=False))
    (args.output / "receipt.json").write_text(json.dumps({
        "census": str(args.census / "receipt.json"),
        "strata": [
            {"source": source, "target_tokens": target, "documents": count}
            for (source, target), count in sorted(receipt.items())
        ],
    }, sort_keys=True))
    print("P1_LONG_SEED_SHORTLIST", len(samples), dict(receipt), flush=True)


if __name__ == "__main__":
    main()
