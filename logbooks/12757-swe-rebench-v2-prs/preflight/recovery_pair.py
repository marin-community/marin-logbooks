# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Use only the cached source rows for the first two PRs in the December 18 queue."""

import csv
import hashlib
from itertools import islice

from common import ROOT, read
from draw import rank
from inventory import SUPPLEMENT

QUEUE_SHA = "4472379d29631ba36e4370267b6127ea791c8ed3aa2f6f283d1300a492f4094e"
SOURCE_SHA = {
    "horiuchi__dtsgenerator-244": "c2db916ec996bbc537ec08bef36865c4460271aee47dd323452889af69189918",
    "pennylaneai__pennylane-7347": "5c54dc1328ae8544e3416522e7935cd25777f969c964f13db83e1ea7372f4d75",
}


def pair():
    pilot = ROOT.parent / "exact-a-pilot"
    original = read(pilot / "manifest.json")
    assert original["revision"] == SUPPLEMENT
    queue = ROOT.parent / "screen-20261218" / "queue.csv"
    with queue.open("rb") as handle:
        assert hashlib.file_digest(handle, "sha256").hexdigest() == QUEUE_SHA
    with queue.open() as handle:
        selected = list(islice(csv.DictReader(handle), 2))
    assert [r["instance_id"] for r in selected] == list(SOURCE_SHA)
    assert ROOT.name == "live-recovery-20261218" and not (ROOT / "limits.json").exists()
    (ROOT / "rows").mkdir(parents=True, exist_ok=True)
    sample = []
    for entry in selected:
        key = entry["instance_id"]
        position = int(entry["global_rank"])
        item = original["sample"][position - 1]
        assert all(str(v) == entry[k] for k, v in item.items() if k != "code")
        assert item["code"] == "A" and rank(item) == entry["order_key"]
        raw = (pilot / "rows" / f"{key}.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA[key]
        target = ROOT / "rows" / f"{key}.json"
        if not target.exists():
            target.write_bytes(raw)
        assert target.read_bytes() == raw
        sample.append(dict(item, arm="recovery", rank=position, order_key=rank(item)))
    return sample
