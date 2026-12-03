# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze source-balanced monitor identities and extract unchanged native grades."""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping

SEEDS = (42, 43, 44)


def token_hash(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def freeze_monitor(rows: list[dict], size: int = 2048) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row["source_task_id"]].append(row)
    base, extra = divmod(size, len(groups))
    source_order = sorted(groups, key=lambda source: hashlib.sha256(f"104:42:{source}".encode()).hexdigest())
    selected = []
    for index, source in enumerate(source_order):
        ordered = sorted(groups[source], key=lambda row: hashlib.sha256(f"104:42:{row['case_id']}".encode()).hexdigest())
        selected.extend(ordered[: base + int(index < extra)])
    assert len(selected) == size
    cases = []
    for row in selected:
        spec = json.loads(row["task_rollout_spec"])
        cases.append(
            {
                "task_id": spec["task"]["id"],
                "source_task_id": row["source_task_id"],
                "family": row["family"],
                "control": row["control"],
                "prompt_token_sha256": row["prompt_token_sha256"],
                "task_rollout_sha256": hashlib.sha256(row["task_rollout_spec"].encode()).hexdigest(),
            }
        )
    cases.sort(key=lambda row: row["task_id"])
    assert len({row["task_id"] for row in cases}) == size
    return {
        "version": "2026.12.03.1",
        "selection": "hash104:42; two cases/source plus third for first640 hash-ranked sources",
        "seeds": list(SEEDS),
        "cases": cases,
        "source_count": len(groups),
        "family_counts": dict(sorted(Counter(row["family"] for row in cases).items())),
        "control_counts": dict(sorted(Counter(row["control"] for row in cases).items())),
        "scoring": "native closure grader unchanged; extract complete rows without recomputing or changing grades",
    }


def monitor_slice(rows: Iterable[dict], manifest: Mapping, *, seed: int, recorded_seed: int) -> list[dict]:
    """Return native rows in manifest order with exact prompt and profile-seed binding."""
    if seed != recorded_seed or seed not in manifest["seeds"]:
        raise ValueError("Monitor dump differs from its pinned profile seed")
    wanted = {case["task_id"]: case for case in manifest["cases"]}
    found = {}
    for row in rows:
        identity = row["task_id"]
        if identity not in wanted:
            continue
        if identity in found:
            raise ValueError("Monitor dump repeats a task identity")
        if token_hash(row["prompt_token_ids"]) != wanted[identity]["prompt_token_sha256"]:
            raise ValueError("Monitor prompt tokens differ from the frozen case")
        found[identity] = row
    if found.keys() != wanted.keys():
        raise ValueError("Monitor dump is missing frozen cases")
    return [found[case["task_id"]] for case in manifest["cases"]]
