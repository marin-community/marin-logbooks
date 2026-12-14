# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Identify untrained leases and compare the intermediate and final Mochi evaluation drains."""

import argparse
import hashlib
import json
from collections import Counter

from marin.rl.skyrl_records import read_stored_skyrl_attempt

from . import generation_balance as balance
from .generation_balance import require

EVENT_SHA256 = {
    "control": "c0453f44aaafd0477453705272a6affc90abbef1d3cd8b187936ba1efd31d3f6",
    "sc8": "edb0de0b7f4de30da173b32d2d8258eaa716956f664e7fb2c25f3b4e89495fc7",
}


def training_events(arm, child):
    """Fetch group metadata without prompts, trajectories or group UIDs."""
    _, start, stop, _ = balance.PINS[arm]
    events = balance.query(
        f"""
        SELECT "cluster" AS origin, job_id, execution_uid, name, seq, timestamp_ms,
          json_get(attributes_json,'step') AS step, json_get(attributes_json,'outcome') AS outcome,
          json_get(attributes_json,'disposition') AS disposition, json_get(body_json,'response_tokens') AS tokens,
          json_get(body_json,'started_unix_ms') AS t0, json_get(body_json,'finished_unix_ms') AS t1,
          json_get(body_json,'rollout_policy_step') AS lease_step, json_get(body_json,'batch_id') AS batch,
          json_get(body_json,'trajectory_count') AS trajectories, json_get(body_json,'call_id') AS call_id
        FROM "telemetry_v1.marinskyrl"
        WHERE service='marinskyrl' AND timestamp_ms >= {start} AND timestamp_ms < {stop}
          AND name IN ('rollout_group_disposition','rollout_call') AND job_id='{child.replace("'", "''")}'
        ORDER BY timestamp_ms, seq LIMIT 2000"""
    )
    canonical = json.dumps(events, sort_keys=True, separators=(",", ":")).encode()
    require(hashlib.sha256(canonical).hexdigest() == EVENT_SHA256[arm], "Event coverage changed")
    return events


def token_count(rows):
    return sum(int(row["tokens"]) for row in rows)


def report(arm, steps, full, guarded, phases, events):
    """Reconcile observed events with the independent group-age extrema on all 20 updates."""
    totals = balance.report(arm, steps, full, guarded, phases)
    uid, start, stop, _ = balance.PINS[arm]
    execution = full[0]["execution_uid"]
    require(0 < len(events) < 2000 and len({e["seq"] for e in events}) == len(events), "Empty, capped or duplicated")
    for e in events:
        require(e["execution_uid"] == execution and e["job_id"].endswith("-" + uid), "Foreign event")
        require(e["origin"] == full[0]["origin"] and start <= e["timestamp_ms"] < stop, "Outside query scope")
        require(1 <= int(e["step"]) <= 20 and 0 < int(e["tokens"]) <= 8 * 16384, "Invalid step or size")
    calls = [e for e in events if e["name"] == "rollout_call"]
    outcomes = [e for e in events if e["name"] == "rollout_group_disposition"]
    require(len(calls) + len(outcomes) == len(events), "Unknown event")
    ids = {c["call_id"] for c in calls}
    require(all(ids) and len(ids) == len(calls), "Duplicate or missing call ID")
    for c in calls:
        require(c["outcome"] == "success" and start <= int(c["t0"]) < int(c["t1"]) < stop, "Invalid call")

    # A group leased at L and consumed at i has lease age i - L. This differs from per-token age.
    latest = 0
    missing = {}
    consumed = [e for e in outcomes if e["disposition"] == "consumed"]
    masked = [e for e in outcomes if e["disposition"] == "fully_masked"]
    require(len(masked) + len(consumed) == len(outcomes), "Unexpected rejection")
    for i in range(1, 21):
        row = steps[i]
        low, high = row["async/staleness_min"], row["async/staleness_max"]
        require(0 <= low <= high <= min(i - 1, 3) and int(low) == low and int(high) == high, "Invalid lease ages")
        latest = max(latest, i - int(low))
        batch = [e for e in consumed if int(e["batch"]) == i]
        for e in batch:
            require(int(e["step"]) == i and int(e["trajectories"]) == 8, "Invalid disposition")
            require(low <= i - int(e["lease_step"]) <= high, "Lease age mismatch")
        if not batch:
            missing[i] = int(row["policy/trained_tokens"])
        else:
            require(len(batch) == 32 and token_count(batch) == row["policy/trained_tokens"], "Partial batch")
        require(sum(int(e["batch"]) == i for e in masked) == row["async/rejected_count"], "Rejection mismatch")
    require(len(consumed) + 32 * len(missing) == 640 and latest == 17, "Unexpected consumption")
    require(missing.keys() == ({18} if arm == "control" else set()), "Disposition coverage changed")
    require(not set(missing).intersection((11, 12, 13)), "Incomplete mid-run evidence")
    late = [c for c in calls if int(c["step"]) > latest]
    require(late and totals["unmatched"] > 0, "Missing terminal work")

    def crossing(step):
        ends = [
            int(r["t1"])
            for r in phases
            if r["execution_uid"] == execution
            and r["name"] == "async_phase_window"
            and r["phase"] == "weight_sync"
            and int(r["step"]) == step
        ]
        require(len(ends) == 1, "Ambiguous sync")
        pending = [c for c in calls if int(c["t0"]) <= ends[0] < int(c["t1"])]
        require(pending and all(int(c["step"]) <= step for c in pending), "Invalid pending calls")
        last = (max(int(c["t1"]) for c in pending) - ends[0]) / 1000
        if step == 10:
            # The records lack a shared call ID. Check multiset containment, never identify a trajectory.
            next_batches = [e for e in consumed if 11 <= int(e["batch"]) <= 13]
            available = Counter((e["lease_step"], e["tokens"]) for e in next_batches)
            observed = Counter((c["step"], c["tokens"]) for c in pending)
            require(not (observed - available), "Inconsistent mid-run totals")
        else:
            require(all(int(c["step"]) > latest for c in pending), "Unresolved final call")
        return dict(
            calls=len(pending),
            whole_group_tokens=token_count(pending),
            last_seconds=last,
            drain_seconds=steps[step]["timing/eval_drain"],
        )

    return dict(
        calls=len(calls),
        consumed_events=len(consumed),
        missing_batches=missing,
        last_trained_lease=latest,
        masked_tokens=token_count(masked),
        observed_untrained_calls=len(late),
        observed_untrained_tokens=token_count(late),
        unmatched=totals["unmatched"],
        untrained_over_gap=token_count(late) / totals["unmatched"],
        residual=totals["unmatched"] - token_count(late) - token_count(masked),
        intermediate=crossing(10),
        final=crossing(20),
    )


def read(arm, root):
    inputs = balance.fetch(root, arm)
    steps = inputs[0]
    uid = balance.PINS[arm][0]
    for i in range(1, 21):
        for key in ("async/staleness_min", "async/staleness_max"):
            require(steps[i]["metric_attempt_ids"][key] == uid, "Foreign age metric")
    record = read_stored_skyrl_attempt(root)
    require(record and record.attempt_id == uid, "Attempt changed")
    return report(arm, *inputs, training_events(arm, record.iris_job_id))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=balance.PINS)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    print(json.dumps(read(args.arm, args.root), indent=2, allow_nan=False))
