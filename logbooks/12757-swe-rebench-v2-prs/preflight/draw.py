# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extend the two existing draws, with separate slots for runtime coverage."""

import hashlib
import heapq
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from freeze_atlas_sample import candidates
from inventory import OUT, SUPPLEMENT

ROOT = OUT / "preflight-20261217"
SEED = "marin-12757-exact-a-pilot-v1"


def rank(item):
    return hashlib.sha256((SEED + "/" + item["instance_id"].casefold()).encode()).hexdigest()


def group(item):
    return item["base_image_name"], item["log_parser"]


def main():
    previous = [
        r
        for name in ("exact-a-pilot", "atlas-sample")
        for r in json.loads((OUT / name / "manifest.json").read_bytes())["sample"]
    ]
    used = {item["instance_id"].casefold() for item in previous}
    counts = Counter()
    by_repo = defaultdict(dict)

    def stream():
        for item in candidates():
            pair = group(item)
            counts[pair] += 1
            if item["instance_id"].casefold() not in used:
                best = by_repo[pair]
                repo = item["repo"].casefold()
                if repo not in best or rank(item) < rank(best[repo]):
                    best[repo] = item
                    if len(best) > 3:
                        del best[max(best, key=lambda k: rank(best[k]))]
            yield item

    draw = heapq.nsmallest(450, stream(), key=rank)
    assert draw[:350] == previous
    primary = draw[350:]
    extra = []
    for pair, best in by_repo.items():
        repos = {row["repo"].casefold() for row in primary if group(row) == pair}
        for repo in sorted(best, key=lambda k: rank(best[k])):
            if len(repos) >= 3:
                break
            if repo not in repos:
                extra.append(best[repo])
                repos.add(repo)

    sample = [dict(row, arm="random", rank=i, order_key=rank(row)) for i, row in enumerate(primary, 351)]
    sample.extend(dict(row, arm="coverage", order_key=rank(row)) for row in sorted(extra, key=rank))
    assert len(sample) == len({r["instance_id"].casefold() for r in sample} - used) == 213
    assert len(counts) == len(set(map(group, sample))) == 59 and sum(counts.values()) == 68608
    assert len({r["repo"].casefold() for r in sample}) == 199
    assert all(Path(i["instance_id"]).name == i["instance_id"] and i["instance_id"] not in (".", "..") for i in sample)
    payload = {
        "dataset": "nebius/SWE-rebench-V2-PRs",
        "revision": SUPPLEMENT,
        "seed": SEED,
        "selection": "Ranks 351 to 450, then top up to 3 repositories per declared base and parser from unseen PRs",
        "groups": [dict(base=a, parser=b, count=n) for (a, b), n in counts.items()],
        "sample": sample,
    }
    data = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()
    path = ROOT / "manifest.json"
    if path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    print(len(sample), len(counts), hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
