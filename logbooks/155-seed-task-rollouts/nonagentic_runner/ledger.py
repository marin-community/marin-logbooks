"""Aggregate the slot workers' per-shard state into the lane's shard ledger and a throughput report.

The workers write one small JSON per shard under ``state/<slot>/<shard_id>.json``. This collects them
incrementally into ``ledger.parquet`` (the lane's coverage record, which coordinator check-ins read)
and prints per-teacher throughput against the wall clock and the assignment teacher-fleet sized.

    uv run python <this file> --out-root s3://.../nonagentic
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

LANE_DIR = Path("/Users/benfeuer/Documents/experiments/active/seed-rollouts/nonagentic-runner")
PLAN = LANE_DIR / "placement.json"
LEDGER = LANE_DIR / "ledger.parquet"
LEDGER_CSV = LANE_DIR / "ledger.csv"
SUMMARY = LANE_DIR / "ledger_summary.json"
MTIMES = LANE_DIR / "ledger_sources.json"
SHARD_SOURCES = LANE_DIR / "shard_sources.json"
MANIFEST = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/shards.parquet"
# Shards shorter than this only collected finished attempts, so their rate is not a slot's rate.
MIN_RATE_SECONDS = 120

COLUMNS = (
    "shard_id", "slot", "source", "teacher", "region", "root", "state", "rows_written", "failures", "pending",
    "n_tasks", "pass", "attempts", "wall_seconds", "prompt_tokens", "completion_tokens", "length_stops",
    "evidence_objects", "first_started_at", "updated_at", "error", "sweep", "endpoint", "config",
)
# Measured mean completion length per teacher (teacher-fleet STATUS.md, rebalance inputs), which turns a
# task count into the assignment's tokens.
MEAN_COMPLETION = {
    "deepseek-v4.1-flash-1214": 2935.3,
    "amazon-ergo-1.0": 2120.9,
    "mistral-5-flash-preview": 4827.7,
    "kimi-k3.1-pro-reap50-h100": 3295.0,
    "muse-spark-open-816b-a42b-nvfp4-h100": 5048.0,
    "inkling-2-small-h100": 10308.3,
    "glm-5.3-awq-int4": 5048.0,
    "hy4-nvfp4-h100": 5048.0,
}
# Implied non-agentic days from teacher-fleet's rebalance table, for comparison with the measured rate.
PLANNED_DAYS = {
    "hy4-nvfp4-h100": 13.08,
    "mistral-5-flash-preview": 11.74,
    "inkling-2-small-h100": 13.91,
    "muse-spark-open-816b-a42b-nvfp4-h100": 11.42,
    "amazon-ergo-1.0": 10.70,
    "glm-5.3-awq-int4": 13.52,
    "kimi-k3.1-pro-reap50-h100": 9.79,
    "deepseek-v4.1-flash-1214": 12.45,
}


def read_state(root: str, seen: dict[str, float]) -> tuple[list[dict], dict[str, float]]:
    """Read the state objects that are new or changed since the last aggregation."""
    base = StoragePath(f"{root}/state")
    if not base.exists():
        return [], {}
    rows: list[dict] = []
    current: dict[str, float] = {}
    for directory, _, filenames in base.walk():
        for name in filenames:
            if not name.endswith(".json"):
                continue
            path = str(directory / name)
            stamp = (directory / name).mtime().timestamp()
            current[path] = stamp
            if seen.get(path) == stamp:
                continue
            document = json.loads((directory / name).read_text())
            rows.append({name: document.get(name) for name in COLUMNS})
    return rows, current


def shard_sources(manifest: str) -> dict[str, str]:
    """Each shard's source, cached beside the ledger; the manifest carries it and the state does not."""
    if SHARD_SOURCES.exists():
        return json.loads(SHARD_SOURCES.read_text())
    with StoragePath(manifest).open("rb") as stream:
        rows = pq.read_table(stream, columns=["shard_id", "source"]).to_pylist()
    mapping = {row["shard_id"]: row["source"] for row in rows}
    SHARD_SOURCES.write_text(json.dumps(mapping))
    return mapping


def load_ledger() -> dict[str, dict]:
    if not LEDGER.exists():
        return {}
    return {row["shard_id"]: row for row in pq.read_table(LEDGER).to_pylist()}


def write_ledger(rows: dict[str, dict]) -> None:
    records = [{name: rows[key].get(name) for name in COLUMNS} for key in sorted(rows)]
    table = pa.Table.from_pylist(records)
    pq.write_table(table, LEDGER)
    with LEDGER_CSV.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(records)


def summarise(rows: dict[str, dict], plan: dict) -> dict:
    """Per-teacher coverage and throughput against the assignment the fleet was sized for."""
    now = datetime.now(UTC)
    by_teacher: dict[str, dict] = defaultdict(lambda: {"shards": 0, "tasks": 0})
    for slot in plan["slots"]:
        bucket = by_teacher[slot["teacher"]]
        bucket["slots"] = bucket.get("slots", 0) + 1
        bucket["shards"] += slot["shards"]
        bucket["tasks"] += slot["tasks"]
    observed: dict[str, dict] = defaultdict(
        lambda: {"complete": 0, "partial": 0, "failed": 0, "running": 0, "rows": 0, "failures": 0,
                 "completion_tokens": 0, "first": None, "rates": [], "attempts": 0, "length_stops": 0,
                 "evidence_objects": 0, "shards_with_evidence": 0}
    )
    for row in rows.values():
        bucket = observed[row["teacher"]]
        bucket[row["state"]] = bucket.get(row["state"], 0) + 1
        bucket["rows"] += row["rows_written"] or 0
        bucket["failures"] += row["failures"] or 0
        bucket["completion_tokens"] += row["completion_tokens"] or 0
        bucket["attempts"] += row["attempts"] or 0
        bucket["length_stops"] += row["length_stops"] or 0
        if row.get("evidence_objects"):
            bucket["evidence_objects"] += row["evidence_objects"]
            bucket["shards_with_evidence"] += 1
        # A shard that ran fresh for at least two minutes measures one slot's completion rate; a quick
        # resume only collects finished attempts and would read as an implausibly fast shard.
        if row["state"] in ("complete", "partial") and (row["wall_seconds"] or 0) >= MIN_RATE_SECONDS and row["completion_tokens"]:
            bucket["rates"].append(row["completion_tokens"] / row["wall_seconds"])
        started = row["first_started_at"]
        if started and (bucket["first"] is None or started < bucket["first"]):
            bucket["first"] = started
    report = {"generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "teachers": {}}
    for teacher, slot_bucket in sorted(by_teacher.items()):
        seen = observed[teacher]
        first = datetime.strptime(seen["first"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC) if seen["first"] else None
        hours = (now - first).total_seconds() / 3600 if first else 0.0
        per_slot = statistics.median(seen["rates"]) if seen["rates"] else None
        rate = per_slot * slot_bucket.get("slots", 0) if per_slot else None
        remaining_tasks = slot_bucket["tasks"] - seen["rows"]
        remaining_tokens = remaining_tasks * MEAN_COMPLETION[teacher]
        report["teachers"][teacher] = {
            "slots": slot_bucket.get("slots", 0),
            "shards": slot_bucket["shards"],
            "tasks": slot_bucket["tasks"],
            "shards_complete": seen["complete"],
            "shards_partial": seen["partial"],
            "shards_failed": seen["failed"],
            "shards_running": seen["running"],
            "rows_written": seen["rows"],
            "failures": seen["failures"],
            "completion_tokens": seen["completion_tokens"],
            "elapsed_hours": round(hours, 2),
            "measured_shards": len(seen["rates"]),
            "attempts": seen["attempts"],
            "length_stops": seen["length_stops"],
            "length_stop_rate": round(seen["length_stops"] / seen["attempts"], 4) if seen["attempts"] else None,
            "evidence_objects_per_shard": (
                round(seen["evidence_objects"] / seen["shards_with_evidence"], 2)
                if seen["shards_with_evidence"]
                else None
            ),
            "completion_tokens_per_second_per_slot": round(per_slot, 1) if per_slot else None,
            "completion_tokens_per_second": round(rate, 1) if rate else None,
            "remaining_days_at_rate": round(remaining_tokens / rate / 86400, 1) if rate else None,
            "planned_days": PLANNED_DAYS[teacher],
        }
    report["totals"] = {
        "shards": len(rows),
        "complete": sum(1 for row in rows.values() if row["state"] == "complete"),
        "partial": sum(1 for row in rows.values() if row["state"] == "partial"),
        "failed": sum(1 for row in rows.values() if row["state"] == "failed"),
        "running": sum(1 for row in rows.values() if row["state"] == "running"),
        "rows": sum(row["rows_written"] or 0 for row in rows.values()),
        "tasks_planned": sum(slot["tasks"] for slot in plan["slots"]),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", required=True, help="Lane root holding the workers' state directory.")
    parser.add_argument("--plan", default=str(PLAN), help="Placement summary from placement.py.")
    parser.add_argument("--manifest", default=None, help="The shard manifest, for each shard's source.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    plan = json.loads(Path(arguments.plan).read_text())
    manifest = arguments.manifest or plan.get("manifest") or MANIFEST
    seen = json.loads(MTIMES.read_text()) if MTIMES.exists() else {}
    fresh, current = read_state(arguments.out_root, seen)
    present = {Path(path).stem for path in current}
    records = {key: row for key, row in load_ledger().items() if key in present}
    records.update({row["shard_id"]: row for row in fresh if row["shard_id"]})
    sources = shard_sources(manifest)
    for shard_id, row in records.items():
        row["source"] = sources.get(shard_id)
    write_ledger(records)
    MTIMES.write_text(json.dumps(current))
    report = summarise(records, plan)
    SUMMARY.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["totals"], indent=1))
    header = (f"{'teacher':38} {'slots':>5} {'shards':>7} {'done':>6} {'part':>5} {'fail':>5} {'rows':>7} "
              f"{'n':>3} {'tok/s':>9} {'shard-days':>10} {'planned':>8} {'len%':>5} {'obj/shard':>9}")
    print(header)
    for teacher, entry in report["teachers"].items():
        print(
            f"{teacher:38} {entry['slots']:5d} {entry['shards']:7d} {entry['shards_complete']:6d} "
            f"{entry['shards_partial']:5d} {entry['shards_failed']:5d} {entry['rows_written']:7d} "
            f"{entry['measured_shards']:3d} {entry['completion_tokens_per_second'] or 0:9.1f} "
            f"{entry['remaining_days_at_rate'] or 0:9.1f} {entry['planned_days']:8.1f} "
            f"{(entry['length_stop_rate'] or 0) * 100:5.1f} {entry['evidence_objects_per_shard'] or 0:9.2f}"
        )


if __name__ == "__main__":
    main()
