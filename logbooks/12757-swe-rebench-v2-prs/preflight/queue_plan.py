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
RECOVERY_BLOCK = 5792
FAILED_KEY = "nvim-lua__plenary.nvim-347"
RECEIPT_SHA = "85896dd7cdca5e7a376a3d2b913489739c178ee159a946e19ee72fdd03bc0fd1"
CHECKOUT_RECEIPT_SHA = "341e6416d9c318c01489c19fff9eb3cbedcdbeeedb75d5620c7239bb8d9fb222"
IMAGE_PREFIX = "cr.hf.co/open-athena/rl-data-swe-rebench-v2@sha256:"
HELD_IMAGE = IMAGE_PREFIX + "848569ed10df7a7e924bfb700cec2dfede6660adafb07cad60ad4be2283e27ab"
REMAINING_IMAGES = {
    IMAGE_PREFIX + "1f112d4b64c60429c0a4ec5f4133f27c831445abc3743296ae66ff181964b364",
    IMAGE_PREFIX + "85282cf21ed3df48bfa5aeef0de280f9a806ffe2e78952a9bfc307dad8644f77",
    IMAGE_PREFIX + "892470b7c8fab50822cec825ea9e64dec19197e2cd3288afbdc480cb3201facf",
    IMAGE_PREFIX + "8c9be5b316d9c82d3f40de3fcf1ea07b0f10b8cb990ec819d59a3972f0be36ad",
}


def check_probes(proof):
    probes = proof["probes"]
    assert proof["inventory_empty"] and proof["held_image"] == HELD_IMAGE
    assert len(probes) == len({p["sandbox"] for p in probes}) == len(REMAINING_IMAGES)
    assert {p["image"] for p in probes} == REMAINING_IMAGES
    assert all(p["before"] == "OPEN" and p["after"] == "CLOSED" and p["deleted"] for p in probes)


def hold_image(rows, holds):
    # Keep the first failed control in the ledger so replay accounts for its receipt and cost.
    for key, row in list(rows.items()):
        if row["image"] == HELD_IMAGE:
            if key != FAILED_KEY:
                holds.append(dict(key=key, reason="quarantined_image"))
                del rows[key]
        else:
            assert row["image"] in REMAINING_IMAGES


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
