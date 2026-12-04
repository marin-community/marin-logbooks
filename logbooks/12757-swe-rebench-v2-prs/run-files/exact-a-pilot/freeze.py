# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze the first cross-repository exact-A pilot. Run with the logbook on PYTHONPATH."""

import hashlib
import json
from heapq import nsmallest
from pathlib import Path

from huggingface_hub import HfFileSystem
from inventory import SUPPLEMENT, batches

SEED = "marin-12757-exact-a-pilot-v1"
COLUMNS = [
    "instance_id",
    "repo",
    "base_commit",
    "meta.llm_metadata.code",
    "install_config.base_image_name",
    "install_config.log_parser",
]
MANIFEST = Path(__file__).with_name("manifest.json")


def eligible_prs():
    seen = set()
    eligible = 0
    position = 0
    for shard, offset, batch in batches(HfFileSystem(), "SWE-rebench-V2-PRs", SUPPLEMENT, 3, COLUMNS):
        for i, row in enumerate(batch.to_pylist()):
            key = row["instance_id"].casefold()
            if key in seen:
                continue
            seen.add(key)
            annotation = (row["meta"] or {}).get("llm_metadata") or {}
            if annotation.get("code") != "A":
                continue
            eligible += 1
            yield {
                "instance_id": row["instance_id"],
                "repo": row["repo"],
                "base_commit": row["base_commit"],
                "code": "A",
                **row["install_config"],
                "shard": shard,
                "row": offset + i,
                "split_row": position + i,
            }
        position += batch.num_rows
    assert (position, len(seen), eligible) == (126300, 122910, 68608)


def rank(row):
    return hashlib.sha256((SEED + "/" + row["instance_id"].casefold()).encode()).digest()


if __name__ == "__main__":
    sample = nsmallest(100, eligible_prs(), key=rank)
    assert len({r["instance_id"].casefold() for r in sample}) == 100
    result = {
        "dataset": "nebius/SWE-rebench-V2-PRs",
        "revision": SUPPLEMENT,
        "seed": SEED,
        "eligible_distinct_prs": 68608,
        "selection": "first occurrence per case-folded PR in shard order, exact A, then lowest 100 sha256(seed/id)",
        "audit_and_resource_subset": [r["instance_id"] for r in sample[:10]],
        "sample": sample,
    }
    body = json.dumps(result, indent=2) + "\n"
    if MANIFEST.exists():
        assert MANIFEST.read_text() == body, "Existing frozen manifest differs"
    else:
        with MANIFEST.open("x") as file:
            file.write(body)
