# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fixed December 18 queue, including the two completed recovery cases."""

import csv
import hashlib
import time
from datetime import UTC, datetime
from pathlib import Path

from common import CONTROL_SECONDS, ROOT, read, save

REVISION = "fbf0ecf50f268d5344149e2f0097db6bede83737"
QUEUE_SHA = "4472379d29631ba36e4370267b6127ea791c8ed3aa2f6f283d1300a492f4094e"
CONTINUATION = "7204b3a0c06b739e004ad8b88fef7f4ceb0637db946051dafc8b81a88528304d"
FIRST = 3
LAST = 53535
# Keep the remainder of the early draws together. Fresh blocks follow in queue order.
FRESH = 160
SIZE = 512
LABEL = "p12757-dec18-" + QUEUE_SHA[:10]
PREP_BUDGET = 48 * 3600
TOTAL = 5000 * 3600
WORKERS = 24
DEADLINE = datetime(2027, 1, 3, tzinfo=UTC).timestamp()
RESERVE_BYTES = 6 * 1024**3


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def limits(root, *, initialize=False):
    assert root.name == "queue-20261218" and CONTROL_SECONDS == 900
    path = root / "allocation.json"
    values = dict(
        sha=QUEUE_SHA, deadline=DEADLINE, seconds=TOTAL, staging=PREP_BUDGET, workers=WORKERS, control_seconds=900
    )
    if initialize and not path.exists():
        if (root / "staging").exists() or (root / "blocks").exists():
            raise ValueError("Missing original allocation")
        save(path, {**values, "created": time.time()})
    actual = read(path)
    if actual != {**values, "created": actual["created"]}:
        raise ValueError("Allocation changed")
    return actual


def blocks():
    return [FIRST, *range(FRESH, LAST + 1, SIZE)]


def length(start):
    return FRESH - FIRST if start == FIRST else min(SIZE, LAST - start + 1)


def rows(root):
    live = root.parent / "live-recovery-20261218"
    cursor = live / "continuation.json"
    source = root.parent / "screen-20261218" / "queue.csv"
    assert digest(cursor) == CONTINUATION and digest(source) == QUEUE_SHA
    prior = read(cursor)
    assert prior["next_queue_position"] == FIRST and prior["remaining"] == LAST - FIRST + 1
    assert prior["frozen_queue_sha256"] == QUEUE_SHA
    previous = ""
    with source.open(newline="") as handle:
        for pos, entry in enumerate(csv.DictReader(handle), 1):
            key = entry["instance_id"]
            assert pos == int(entry["queue_position"]) and previous < entry["order_key"]
            assert Path(key).name == key and len(key.encode()) < 240
            previous = entry["order_key"]
            if pos < FIRST:
                old = prior["reviewed"][pos - 1]
                assert key == old["key"]
                for r in old["records"]:
                    folder = live / "attempts" / previous[:16] / f"{r['control']}-{r['number']}"
                    assert digest(folder / "receipt.json") == r["sha256"]
            elif pos == FIRST:
                assert key == prior["next_key"] and int(entry["global_rank"]) == prior["next_global_rank"]
            entry["rank"] = int(entry.pop("global_rank"))
            for k in ("row", "split_row", "queue_position"):
                entry[k] = int(entry[k])
            yield dict(entry, code="A", arm="screen")
    assert pos == LAST


def plan(root):
    batch = []
    directory = root / "plans"
    directory.mkdir(exist_ok=True)
    for entry in rows(root):
        pos = entry["queue_position"]
        batch.append(entry)
        if pos not in (2, FRESH - 1, LAST) and len(batch) < SIZE:
            continue
        first = batch[0]["queue_position"]
        pin = dict(dataset="nebius/SWE-rebench-V2-PRs", revision=REVISION, sample=batch)
        path = directory / f"{first}.json"
        if path.exists():
            assert read(path) == pin
        else:
            save(path, pin)
        batch = []
    assert not batch and sum(map(length, blocks())) == LAST - FIRST + 1
    print("Verified queue and previous receipts.", len(blocks()), "blocks,", LAST - FIRST + 1, "unseen entries")


if __name__ == "__main__":
    plan(ROOT)
