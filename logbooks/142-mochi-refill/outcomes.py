# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join FineStore submission outcomes to training consumption without reading message text."""

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from rigging.filesystem.s3_compat import configure_coreweave_s3


def report(launch: Path, trace: Path, steps: int, commit: str | None = None):
    cfg = yaml.safe_load(launch.read_bytes())["config"]
    attempt = cfg["run"]["attempt_id"]
    uri = cfg["artifacts"]["export_root"] + "/run-records"
    view = ReadView.at(uri, commit, cache_bytes=0) if commit else ReadView(uri, cache_bytes=0)
    events = []
    for i in range(1, steps + 1):
        events.extend(json.loads((trace / f"train-{i}.json").read_bytes())["events"])
        # An evaluation can finish work submitted during the corresponding training step.
        drain = trace / f"drain-{i}.json"
        if drain.is_file():
            events.extend(json.loads(drain.read_bytes())["events"])
    quotas = cfg["skyrl"]["trainer"]["rollout_buffer"]["groups_per_family"]
    families = {e[3]: e[4] for e in events if e[0] == "lease"}
    used = {e[3]: e[2] for e in events if e[0] == "dispose" and e[4] == "consumed"}
    for i in range(1, steps + 1):
        assert Counter(families[k] for k, s in used.items() if s == i) == quotas

    columns = ["group_id", "repetition_index", "retry_index", "outcome", "stop_reason", "failure"]
    where = [("attempt_id", "==", attempt), ("phase", "==", "train")]
    rows = view.scan(ROLLOUT_ATTEMPTS_TABLE, columns=columns, where=where).to_pylist()
    latest = {}
    retries = Counter()
    for row in rows:
        group = row["group_id"]
        if group not in used:
            continue
        key = (group, row["repetition_index"])
        if key in latest:
            retries[families[group]] += 1
            assert row["retry_index"] != latest[key]["retry_index"]
            if row["retry_index"] < latest[key]["retry_index"]:
                continue
        latest[key] = row
    assert set(latest) == {(g, i) for g in used for i in range(8)}
    counts = Counter()
    for (group, _), row in latest.items():
        failure = row["failure"] or {}
        counts[
            families[group],
            row["outcome"]["status"],
            row["stop_reason"] or "",
            failure.get("category") or "",
            failure.get("exception_type") or "",
            failure.get("cause_type") or "",
            failure.get("operation") or "",
        ] += 1
    return {
        "attempt": attempt,
        "commit": view.token.commit_id,
        "through_update": steps,
        "responses": len(latest),
        "retries_of_consumed": retries,
        "fields": ["family", "status", "stop", "category", "exception", "cause", "operation", "responses"],
        "counts": [[*key, value] for key, value in sorted(counts.items())],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("launch", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("steps", type=int)
    parser.add_argument("--commit")
    configure_coreweave_s3()
    print(json.dumps(report(**vars(parser.parse_args())), sort_keys=True, indent=2))
