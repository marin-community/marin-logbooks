# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join the original controls for the three repositories and stage the reviewed shortlist."""

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from itertools import pairwise
from statistics import median

import pyarrow as pa
import pyarrow.parquet as pq
from inventory import HERE, OUT

# Qualitative review is recorded in prompt-review.md and extension-review.md.
SHORTLIST = {
    "xgcm__xgcm-456",
    "astropy__specutils-1104",
    "astropy__specutils-1141",
    "astropy__specutils-1185",
    "pysal__libpysal-640",
    "pysal__libpysal-709",
}


def command_exit(control):
    log = OUT / control["evidence"] / "verifier" / "test_output.log"
    if not log.is_file():
        return None
    matches = re.findall(r"^test_cmd exit code: (-?\d+)$", log.read_text(errors="replace"), re.MULTILINE)
    return int(matches[-1]) if matches else None


def ledger():
    windows = []
    sandbox_ids = set()
    for parent in (OUT / "replay", OUT / "scipy-repair", OUT / "extension" / "replay"):
        for log in parent.glob("attempt-*/*/lifecycle.log"):
            stamps = {}
            for line in log.read_text().splitlines():
                timestamp, payload = line.split(" {", maxsplit=1)
                event = json.loads("{" + payload)
                action = event["event"]
                stamps[action] = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S,%f")
                if action == "created":
                    identity = event["sandbox_id"]
                    if identity in sandbox_ids:
                        raise ValueError(f"Duplicate sandbox in {log}")
                    sandbox_ids.add(identity)
            windows.append((stamps["create_requested"], stamps["deleted"]))
    windows.sort()
    assert len(windows) == len(sandbox_ids)
    assert all(end <= next_start for (_, end), (next_start, _) in pairwise(windows))
    return dict(
        confirmed_deletions=len(windows),
        unique_sandboxes=len(sandbox_ids),
        cumulative_sandbox_minutes=sum((end - start).total_seconds() for start, end in windows) / 60,
    )


def compare():
    extension = OUT / "extension"
    sealed = set(json.loads((HERE / "atlas-overlap.json").read_text())["supplement_overlap"])
    by_repo = defaultdict(list)
    candidate_ids = []
    for parent in (OUT, extension):
        for result in json.loads((parent / "control-summary.json").read_text())["rows"]:
            key = result["instance_id"]
            raw = json.loads((OUT / "rows" / f"{key}.json").read_text())
            controls = result["controls"]
            roles = [(c["agent"], c["repeat"]) for c in controls]
            assert sorted(roles) == [("nop", 1), ("nop", 2), ("oracle", 1), ("oracle", 2)]
            exits = [command_exit(c) for c in controls if c["agent"] == "oracle"]
            clean = result["mechanical_pass"] and exits == [0, 0]
            if clean and key in SHORTLIST:
                candidate_ids.append(key)
            contract = [
                raw[k] for k in ("repo", "base_commit", "install_config", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS")
            ]
            by_repo[raw["repo"].casefold()].append(
                dict(
                    pr=key,
                    in_sealed_v21=key.casefold() in sealed,
                    upstream_binary=result["binary_rewards_match"],
                    named=result["mechanical_pass"],
                    clean=clean,
                    oracle_exit=exits,
                    baseline=[c["result"] for c in controls if c["agent"] == "nop"],
                    gold=[c["result"] for c in controls if c["agent"] == "oracle"],
                    contract_sha256=hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest(),
                    sandbox_minutes=sum(c["sandbox_seconds"] for c in controls) / 60,
                    setup_seconds=[
                        c["provision_and_setup_seconds"]
                        for c in controls
                        if c["provision_and_setup_seconds"] is not None
                    ],
                )
            )
    summary = {}
    for repo, rows in by_repo.items():
        assert len(rows) == 10
        summary[repo] = dict(
            sampled=len(rows),
            binary=sum(r["upstream_binary"] for r in rows),
            named=sum(r["named"] for r in rows),
            clean=sum(r["clean"] for r in rows),
            distinct_clean_contracts=len({r["contract_sha256"] for r in rows if r["clean"]}),
            candidates=[r["pr"] for r in rows if r["pr"] in candidate_ids],
            sandbox_minutes=sum(r["sandbox_minutes"] for r in rows),
            median_setup_seconds=median(s for r in rows for s in r["setup_seconds"]),
        )
    candidates = []
    for parent in (OUT, extension):
        table = pq.read_table(parent / "mechanically-verified.parquet")
        candidates.extend(r for r in table.to_pylist() if r["instance_id"] in candidate_ids)
    assert sorted(r["instance_id"] for r in candidates) == sorted(candidate_ids)
    pq.write_table(pa.Table.from_pylist(candidates, schema=table.schema), extension / "curation-candidates.parquet")
    record = dict(
        repositories=summary,
        raw_pr_count=sum(len(rows) for rows in by_repo.values()),
        controls=120,
        in_sealed_v21=sum(r["in_sealed_v21"] for rows in by_repo.values() for r in rows),
        resource_account_including_separate_repairs=ledger(),
        rows=by_repo,
    )
    (extension / "three-repository-results.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    compare()
