# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Join FineStore submission outcomes to training consumption without reading message text."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from rigging.filesystem.s3_compat import configure_coreweave_s3

PROOF_RESULTS = {
    "empty_proof",
    "proof_too_long",
    "reply_too_long",
    "compile_timeout",
    "compile_failed",
    "compile_crashed",
    "export_timeout",
    "export_crashed",
    "export_rejected",
    "proof_data_missing_or_unreadable",
    "cleanup_timeout",
    "verify_timeout",
    "accepted",
    "rejected",
}


def proof_result(row):
    """Retain only fixed labels emitted by lean_grade.py. Never return a grader stream."""
    if row["outcome"]["status"] != "graded":
        return row["outcome"]["status"]
    for grade in row["grades"]:
        process = grade["process"] or {}
        if grade["source"] != "task_grading" or process.get("exit_code") != 0:
            continue
        for line in reversed((process.get("stderr") or {}).get("text", "").splitlines()):
            try:
                detail = json.loads(line)
            except ValueError:
                continue
            if not isinstance(detail, dict) or "status" not in detail:
                continue
            label = detail["status"]
            if isinstance(label, str) and label in PROOF_RESULTS:
                assert grade["score"] == (1.0 if label == "accepted" else 0.0)
                return label
            return "unknown_status"
    return "missing_status"


def peak(intervals, pad=0):
    """Simultaneous intervals ending at the recorded completion times. Count a tie as a release first."""
    edges = Counter()
    for end, seconds in intervals:
        assert seconds >= 0
        edges[end - seconds - pad] += 1
        edges[end + pad] -= 1
    high = active = 0
    for time in sorted(edges):
        active += edges[time]
        high = max(high, active)
    assert active == 0
    return high


def load(rows, families):
    """Estimate overlap on recorded attempts. This omits live and unarchived work and cannot guarantee capacity."""
    by_family = defaultdict(list)
    missing = Counter()
    statuses = defaultdict(Counter)
    for row in rows:
        family = families.get(row["group_id"], "unmatched")
        statuses[family][row["outcome"]["status"]] += 1
        if family not in ("goedel", "calibforge"):
            continue
        metrics = {m["name"]: m["value"] for m in row["metrics"]}
        # Proof verification is at the end. Tool machines may be held throughout the attempt.
        fields = ("timing/setup", "timing/grading") if family == "goedel" else ("timing/attempt",)
        if not all(key in metrics for key in fields):
            missing[family] += 1
            continue
        duration = sum(metrics[key] for key in fields)
        by_family[family].append((row["finished_at_ms"] / 1000, duration))

    def summary(intervals):
        seconds = sorted(duration for _, duration in intervals)
        return dict(
            n=len(seconds),
            seconds=sum(seconds),
            p50=seconds[math.ceil(len(seconds) / 2) - 1],
            p95=seconds[math.ceil(len(seconds) * 0.95) - 1],
            max=seconds[-1],
            peak=peak(intervals),
            peak_with_10s_margin_each_side=peak(intervals, 10),
        )

    periods = {family: summary(items) for family, items in by_family.items()}
    if periods:
        periods["combined"] = summary([i for items in by_family.values() for i in items])
    return dict(archived_statuses=statuses, missing_durations=missing, estimated_overlap=periods)


def consumed_times(events, used, families, rows):
    """Match the response clock to the inner engine clock, including every retry of a consumed response."""
    timings = {event[3]: event[6] for event in events if event[0] == "commit" and event[3] in used}
    assert set(timings) == set(used)
    records = defaultdict(dict)
    for row in rows:
        if row["group_id"] in used:
            index = (row["group_id"], row["repetition_index"])
            assert row["retry_index"] not in records[index]
            records[index][row["retry_index"]] = row

    counts = defaultdict(Counter)
    samples = defaultdict(lambda: defaultdict(list))
    for group, times in timings.items():
        name = families[group]
        part = counts[name]
        buckets = samples[name]
        assert len(times) == 8
        for i, (start, finish, retries) in enumerate(times):
            chain = records[group, i]
            assert set(chain) == set(range(retries + 1))
            part["responses"] += 1
            part["attempts"] += len(chain)
            buckets["response_s"].append(finish - start)
            # Both wall-clock readings are from the worker running the response.
            lag = finish - chain[retries]["finished_at_ms"] / 1000
            buckets["after_last_attempt_s"].append(lag)
            metrics = [{d["name"]: d["value"] for d in attempt["metrics"]} for attempt in chain.values()]
            for m in metrics:
                if "setup_completed" in m:
                    part["setup_observed"] += 1
                    part["setup_completed"] += int(m["setup_completed"])
                for key in ("setup", "grading"):
                    if "timing/" + key in m:
                        buckets[key + "_s"].append(m["timing/" + key])
            if not all("timing/attempt" in m for m in metrics):
                part["missing_inner_clock"] += 1
                continue
            duration = sum(m["timing/attempt"] for m in metrics)
            # Wall-clock versus monotonic timers can differ slightly. Flag large discrepancies.
            outside = finish - start - duration
            if outside < -0.05 or lag < -0.05:
                part["clock_conflicts"] += 1
                continue
            buckets["attempts_s"].append(duration)
            buckets["outside_attempts_s"].append(max(0.0, outside))
    assert sum(part["attempts"] for part in counts.values()) == sum(len(chain) for chain in records.values())

    def stats(values):
        ordered = sorted(values)
        n = len(ordered)
        return dict(n=n, total=sum(ordered), p50=ordered[(n - 1) // 2], p95=ordered[math.ceil(0.95 * n) - 1])

    return {
        family: dict(counts=counts[family], **{key: stats(values) for key, values in buckets.items()})
        for family, buckets in sorted(samples.items())
    }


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

    closed = trace / "closed.json"
    if closed.is_file():
        families.update({e[3]: e[4] for e in json.loads(closed.read_bytes())["events"] if e[0] == "lease"})
    columns = [
        "group_id",
        "repetition_index",
        "retry_index",
        "outcome",
        "grades",
        "stop_reason",
        "failure",
        "finished_at_ms",
        "metrics",
    ]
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
        "consumed_proofs": Counter(
            proof_result(row) for (group, _), row in latest.items() if families[group] == "goedel"
        ),
        "all_training": load(rows, families),
        "consumed_times": consumed_times(events, used, families, rows),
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
