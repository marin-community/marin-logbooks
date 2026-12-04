# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter, defaultdict

from huggingface_hub import HfFileSystem
from inventory import SUPPLEMENT, batches

cols = [
    "instance_id",
    "repo",
    "pull_number",
    "base_commit",
    "install_config.base_image_name",
    "install_config.log_parser",
    "meta.llm_metadata.code",
]
seen = {}
diff = defaultdict(set)
counts = Counter()
a = Counter()
ex = {}
n = 0
for _shard, _offset, b in batches(HfFileSystem(), "SWE-rebench-V2-PRs", SUPPLEMENT, 3, cols):
    for r in b.to_pylist():
        key = r["instance_id"].casefold()
        config = r["install_config"]
        base = config["base_image_name"]
        meta = (r["meta"] or {}).get("llm_metadata") or {}
        fields = (
            r["instance_id"],
            r["repo"].casefold(),
            r["pull_number"],
            r["base_commit"],
            base,
            config["log_parser"],
            meta.get("code"),
        )
        if key in seen:
            first, at = seen[key]
            counts[key] += 1
            for i, (x, y) in enumerate(zip(first, fields, strict=True)):
                if x != y:
                    diff[i].add(key)
                    ex.setdefault(i, (key, at, n))
            ex.setdefault("any", (key, at, n))
        else:
            seen[key] = (fields, n)
            if fields[-1] == "A":
                a[base] += 1
        n += 1
print(
    json.dumps(
        dict(
            n=n,
            ids=len(seen),
            hist=Counter(counts.values()),
            diff={str(k): len(v) for k, v in diff.items()},
            examples=ex,
            exact_A_base=a,
        ),
        indent=2,
    )
)
