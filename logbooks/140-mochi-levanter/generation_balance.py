# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile two frozen Mochi attempts and measure duty with and without evaluation drain."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from finestore.rl.run_records import read_attempt_metrics
from marin.rl.skyrl_records import read_stored_skyrl_attempt
from rigging.filesystem.s3_compat import configure_coreweave_s3

# Attempt ID, regional query bounds and expected end of the final weight-sync window (Unix ms).
PINS = {
    "control": ("a90adef5b8cf", 1797225357000, 1797231800000, 1797230248426),
    "sc8": ("a0ea43e19d61", 1797232200000, 1797239300000, 1797237695638),
}
SAVED_METRICS = {
    "control": "7d69d93d29360dcba5539f2cb88a8db9a46e7b6af8468e6a5cb217927d1d4a56",
    "sc8": "f77648600e05cd4deef40c7a55ec6305e27567a9fa2c7d3f518c364cc0be023a",
}
COUNTERS = ("generation_tokens_total", "request_generation_tokens_sum", "request_generation_tokens_count")
KEYS = ("origin", "execution_uid", "node_name", "process_index", "name", "attributes_json")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def rows(text):
    return [json.loads(line) for line in text.splitlines()]


def query(sql):
    data = subprocess.check_output(["finelog", "query", "cw-us-east-08a", "--format", "jsonl"], input=sql, text=True)
    return rows(data)


def fetch(root, arm):
    """Read the selected native attempt and bounded same-region Finelog aggregates."""
    configure_coreweave_s3()
    uid, start, stop, anchor = PINS[arm]
    record = read_stored_skyrl_attempt(root)
    require(record and record.attempt_id == uid and record.config and record.result, "Wrong or missing attempt")
    child = record.iris_job_id
    require(child and child == record.result.iris_job_id and record.result.state == "succeeded", "Wrong GPU job")
    require(record.result.attempt_id == uid and record.result.iris_job_state == "succeeded", "Wrong child receipt")
    buffer = record.config["skyrl"]["trainer"]["rollout_buffer"]
    require(buffer["batch_policy"] == "full_batch" and buffer["max_staleness_steps"] == 3, "Wrong lease policy")
    steps = read_attempt_metrics(record.config["artifacts"]["export_root"], uid)
    require(all("metric_attempt_ids" in r for r in steps.values()), "Missing provenance")
    scope = f"""FROM "telemetry_v1.marinskyrl"
      WHERE service='marinskyrl' AND job_id='{child.replace("'", "''")}'"""

    def counters(lo, hi):
        return query(
            f"""
        WITH marks AS (
          SELECT "cluster" AS origin, execution_uid, node_name, process_index, name, attributes_json,
            timestamp_ms, value,
            lag(value) OVER (PARTITION BY "cluster", execution_uid, node_name, process_index, name, attributes_json
                             ORDER BY timestamp_ms, seq) AS prev
          {scope} AND timestamp_ms >= {lo} AND timestamp_ms < {hi} AND name IN {COUNTERS}
        )
        SELECT origin,execution_uid,node_name,process_index,name,attributes_json,
          min(timestamp_ms) AS start_ms, max(timestamp_ms) AS end_ms, count(*) AS samples,
          min(value) AS low,max(value) AS high,
          sum(CASE WHEN prev > value THEN 1 ELSE 0 END) AS resets,
          sum(CASE WHEN prev IS NULL THEN 0.0 ELSE value-prev END) AS change
        FROM marks GROUP BY 1,2,3,4,5,6 LIMIT 500"""
        )

    events = query(
        f"""
      SELECT execution_uid, name, json_get(attributes_json,'step') AS step,
      json_get(attributes_json,'phase') AS phase, json_get(body_json,'finished_unix_ms') AS t1
      {scope} AND timestamp_ms >= {start} AND timestamp_ms < {stop} AND name='async_phase_window' LIMIT 500"""
    )
    return steps, counters(start, stop), counters(*bounds(anchor, steps)), events


def bounds(anchor, steps):
    return anchor + 15_000, anchor + int(1000 * steps[20]["timing/eval_drain"]) - 15_000


def series(data, start, stop):
    result = {}
    for r in data:
        key = tuple(r[k] for k in KEYS)
        attr = json.loads(r["attributes_json"])
        require(
            attr["metric_source"] == "vllm" and attr["source_temporality"] == "cumulative_snapshot",
            "Wrong metric kind",
        )
        require(key not in result and r["name"] in COUNTERS and r["samples"] >= 2, "Unexpected or duplicate series")
        require(start <= r["start_ms"] < r["end_ms"] < stop and 0 <= r["low"] <= r["high"], "Invalid bounds")
        result[key] = r
    require(len(result) == 384 and len({r["execution_uid"] for r in data}) == 1, "Missing series or mixed executions")
    reporters = [{json.loads(r["attributes_json"])["engine"] for r in data if r["name"] == name} for name in COUNTERS]
    require(len(reporters[0]) == 128 and reporters[0] == reporters[1] == reporters[2], "Reporter mismatch")
    return result


def report(arm, steps, full, drain, events):
    uid, start, stop, anchor = PINS[arm]
    require(set(steps) == set(range(21)), "Incomplete attempt")
    all_rows = series(full, start, stop)
    late = series(drain, *bounds(anchor, steps))
    require(all_rows.keys() == late.keys(), "Different drain series")
    ends = [
        (r["phase"], int(r["t1"]))
        for r in events
        if r["execution_uid"] == full[0]["execution_uid"]
        and r["name"] == "async_phase_window"
        and str(r["step"]) == "20"
        and r["phase"] in ("training", "weight_sync")
    ]
    phases = dict(ends)
    require(len(ends) == len(phases) == 2, "Ambiguous final step")
    require(phases["training"] < phases["weight_sync"] == anchor, "Final step timing mismatch")
    for key, r in all_rows.items():
        tail = late[key]
        require(r["resets"] == 0 and r["change"] == r["high"] - r["low"], "Reset or inconsistent cumulative series")
        require(
            r["low"] <= tail["low"] <= tail["high"] <= r["high"]
            and r["start_ms"] < tail["start_ms"] < tail["end_ms"] < r["end_ms"],
            "Unnested samples",
        )
    counters = {}
    for name in COUNTERS:
        matching = [(r, late[k]) for k, r in all_rows.items() if r["name"] == name]
        initial = sum(r["low"] for r, _ in matching)
        change = sum(r["change"] for r, _ in matching)
        counters[name] = dict(
            initial=initial,
            change=change,
            total=initial + change,
            guarded_change=sum(t["high"] - t["low"] for _, t in matching),
            increasing_engines=sum(t["high"] > t["low"] for _, t in matching),
        )

    def read(i, key):
        r = steps[i]
        if "metric_attempt_ids" in r:
            require(r["metric_attempt_ids"][key] == uid, "Foreign metric writer")
        x = r[key]
        require(math.isfinite(x) and x >= 0, f"Invalid {key} at step {i}")
        return x

    for i in range(1, 21):
        require(
            read(i, "generate/task_rollout/tasks")
            == read(i, "generate/task_rollout/turns")
            == read(i, "consumed/sequences")
            == 256,
            "Wrong batch",
        )
        require(
            read(i, "generate/task_rollout/generated_tokens") == read(i, "policy/trained_tokens") > 0,
            "Loss count mismatch",
        )
        require(
            0 < read(i, "policy/update_seconds") <= read(i, "timing/step") - read(i, "timing/step_wall/evaluation"),
            "Invalid timers",
        )
    for i in (0, 10, 20):
        require(
            read(i, "eval/all/known_stop_count") == 100 and read(i, "eval/all/unknown_stop_count") == 0,
            "Missing evaluation",
        )
        if i:
            require(0 < read(i, "timing/eval_drain") <= read(i, "timing/step_wall/evaluation"), "Invalid drain")

    def total(key, first=2):
        return sum(read(i, key) for i in range(first, 21))

    ev = sum(read(i, "eval/all/response_tokens") for i in (0, 10, 20))
    trained = total("policy/trained_tokens", 1)
    remaining = counters["generation_tokens_total"]["total"] - ev
    require(remaining >= trained, "Insufficient recorded output")
    wall = total("timing/step")
    net = wall - total("timing/step_wall/evaluation")
    drain_seconds = sum(read(i, "timing/eval_drain") for i in (10, 20))
    update = total("policy/update_seconds")
    windows = {
        name: dict(seconds=d, duty_percent=100 * update / d, trained_per_second=total("policy/trained_tokens") / d)
        for name, d in (("exclude_eval", net), ("add_drain", net + drain_seconds), ("all_in_step", wall))
    }
    return dict(
        attempt=uid,
        counters=counters,
        trained=trained,
        evaluation_tokens=ev,
        unmatched=remaining - trained,
        trained_share=trained / remaining,
        guarded_ms=bounds(anchor, steps),
        trained_warm=total("policy/trained_tokens"),
        rejected_warm=total("async/rejected_count"),
        update=update,
        drain=drain_seconds,
        windows=windows,
    )


def saved(directory, arm):
    """Replay the existing offline extracts after validating writer provenance at extraction time."""

    def lines(filename):
        return rows((directory / filename).read_text())

    raw = (directory / f"generation-{arm}.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SAVED_METRICS[arm], "Unknown saved step extract")
    data = json.loads(raw)
    return (
        {int(k): v for k, v in data.items()},
        lines("generation-counters.jsonl" if arm == "control" else "generation-sc8-counters.jsonl"),
        lines(f"generation-{arm}-drain.jsonl"),
        lines("sc-windows.jsonl"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=PINS)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", help="Authorized run root for FineStore and regional telemetry")
    source.add_argument("--saved", type=Path, help="Private directory of archived extracts")
    args = parser.parse_args()
    inputs = fetch(args.root, args.arm) if args.root else saved(args.saved, args.arm)
    print(json.dumps(report(args.arm, *inputs), indent=2, allow_nan=False))
