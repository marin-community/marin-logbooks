# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extend the pilot draw without replacing any previously sampled PR."""

import hashlib
import json
from heapq import nsmallest

from huggingface_hub import HfFileSystem
from inventory import OUT, SUPPLEMENT, batches

DEST = OUT / "atlas-sample"
COLUMNS = [
    "instance_id",
    "repo",
    "base_commit",
    "meta.llm_metadata.code",
    "install_config.base_image_name",
    "install_config.log_parser",
]


def candidates():
    seen = set()
    position = eligible = 0
    for shard, offset, batch in batches(HfFileSystem(), "SWE-rebench-V2-PRs", SUPPLEMENT, 3, COLUMNS):
        for index, row in enumerate(batch.to_pylist()):
            key = row["instance_id"].casefold()
            if key in seen:
                continue
            seen.add(key)
            if ((row["meta"] or {}).get("llm_metadata") or {}).get("code") != "A":
                continue
            eligible += 1
            yield {k: row[k] for k in ("instance_id", "repo", "base_commit")} | {
                "code": "A",
                **row["install_config"],
                "shard": shard,
                "row": offset + index,
                "split_row": position + index,
            }
        position += batch.num_rows
    assert (position, len(seen), eligible) == (126300, 122910, 68608)


def main():
    pilot = json.loads((OUT / "exact-a-pilot" / "manifest.json").read_bytes())
    seed = pilot["seed"]
    ranked = nsmallest(
        350, candidates(), key=lambda r: hashlib.sha256((seed + "/" + r["instance_id"].casefold()).encode()).digest()
    )
    assert len(ranked) == 350 and ranked[:100] == pilot["sample"]
    manifest = {k: pilot[k] for k in ("dataset", "revision", "seed", "eligible_distinct_prs")}
    manifest.update(selection="Ranks 101 through 350 of the original exact-A distinct-PR draw", sample=ranked[100:])
    body = json.dumps(manifest, indent=2) + "\n"
    dest = DEST / "manifest.json"
    if dest.exists():
        assert dest.read_text() == body
    else:
        dest.with_suffix(".tmp").write_text(body)
        dest.with_suffix(".tmp").replace(dest)
    print(f"Verified original 100 and froze 250 additional PRs in {dest}", flush=True)


if __name__ == "__main__":
    main()
