# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Count exact and compound upstream codes using the pilot's PR deduplication rule."""

import json
from collections import Counter

from huggingface_hub import HfFileSystem
from inventory import SUPPLEMENT, batches

DATASET = "SWE-rebench-V2-PRs"
SINGLE_CODES = {"A", *(f"B{i}" for i in range(1, 8))}


def category(code):
    if code is None or not code.strip():
        return "missing"
    if code in SINGLE_CODES:
        return code
    parts = code.split("|")
    if len(parts) > 1 and all(part in SINGLE_CODES for part in parts):
        return "compound_with_A" if "A" in parts else "compound_B_only"
    return "unrecognized"


def census():
    columns = ["instance_id", "meta.llm_metadata.code", "meta.llm_metadata.detected_issues"]
    rows = Counter()
    distinct = Counter()
    first = {}
    conflicts = set()
    flags = Counter()
    shards = Counter()
    flag_coverage = Counter()
    conflicting_a = set()
    a_with_true_flag = 0
    for shard, _, batch in batches(HfFileSystem(), DATASET, SUPPLEMENT, 3, columns):
        shards[shard] += batch.num_rows
        for row in batch.to_pylist():
            key = row["instance_id"].casefold()
            annotation = (row["meta"] or {}).get("llm_metadata") or {}
            code = annotation.get("code")
            label = category(code)
            rows[label] += 1
            if key in first:
                if first[key] != code:
                    conflicts.add(key)
                    if "A" in (code, first[key]):
                        conflicting_a.add(key)
                continue
            first[key] = code
            distinct[label] += 1
            issue_flags = annotation.get("detected_issues") or {}
            flag_coverage.update(k for k, v in issue_flags.items() if isinstance(v, bool))
            active = [k for k, v in issue_flags.items() if v is True]
            flags.update(active)
            a_with_true_flag += int(code == "A" and bool(active))
    assert rows.total() == sum(shards.values()) == 126300
    assert distinct.total() == len(first) == 122910
    return dict(
        dataset=DATASET,
        revision=SUPPLEMENT,
        rows_by_shard=dict(shards),
        code_by_row=dict(rows.most_common()),
        code_by_first_distinct_pr=dict(distinct.most_common()),
        distinct_prs_with_disagreeing_raw_codes=len(conflicts),
        distinct_prs_with_disagreement_on_exact_A=len(conflicting_a),
        exact_A_distinct_prs_with_a_true_flag=a_with_true_flag,
        populated_flags_by_first_distinct_pr=dict(flag_coverage.most_common()),
        true_flags_by_first_distinct_pr=dict(flags.most_common()),
    )


if __name__ == "__main__":
    print(json.dumps(census(), indent=2))
