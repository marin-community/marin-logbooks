# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Export only typed #188 Finelog projections as small compressed manifests."""

import argparse
import gzip
import json
import re
import shutil
import subprocess
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile

FIELDS = (
    "accepted",
    "held",
    "abandoned",
    "invalid",
    "rejected",
    "completed",
    "eligible",
    "flagged",
    "excluded",
    "candidates",
    "rows",
    "trials",
    "controls",
    "pass_rate",
    "counterpart_pass_rate",
    "reward",
    "score",
    "mean",
    "seconds",
    "elapsed_seconds",
    "duration",
    "latency",
    "queued",
    "running",
    "pending",
    "submitted",
    "failed",
    "count",
    "total",
    "bytes",
    "input_tokens",
    "output_tokens",
    "too_easy",
    "in_band",
    "too_hard",
)
JOB = (
    "cluster, regexp_replace(root_job_id, '^/[^/]+/', '') AS root_job, "
    "regexp_replace(job_id, '^/[^/]+/', '') AS job, depth, state, submitted_at_ms, "
    "started_at, finished_at, exit_code, num_tasks, ts"
)
SCHEDULER = (
    "cluster, regexp_replace(root_job_id, '^/[^/]+/', '') AS root_job, ts, pending, assigned, "
    "building, running, oldest_pending_age_ms, oldest_building_age_ms"
)
CAPTURE_STOP = datetime(2027, 1, 2, 12, 50, tzinfo=UTC)


def filter_jobs(column, owner):
    path = f"/{owner}/"
    variants = ("taskforge-188", "taskforge-synth", "tf188-")
    return "(" + " OR ".join(f"{column} LIKE '{path}{prefix}%'" for prefix in variants) + ")"


def time_days():
    first = date(2026, 12, 26)
    for shift in range((CAPTURE_STOP.date() - first).days + 1):
        start = datetime.combine(first + timedelta(days=shift), time(), UTC)
        yield start, min(start + timedelta(days=1), CAPTURE_STOP)


def query_scope(series, start, end, owner):
    if series in {"controller-jobs", "controller-scheduler"}:
        columns, table = (
            (JOB, "iris.controller_db__jobs") if series == "controller-jobs" else (SCHEDULER, "iris.task_state")
        )
        return (
            f'SELECT {columns} FROM "{table}" '
            f"WHERE ts >= TIMESTAMP '{start:%Y-%m-%d %H:%M:%S}' "
            f"AND ts < TIMESTAMP '{end:%Y-%m-%d %H:%M:%S}' AND {filter_jobs('root_job_id', owner)}"
        )
    numeric = ", ".join(f"try_cast(json_get(payload, '{field}') AS DOUBLE) AS \"{field}\"" for field in FIELDS)
    populated = " OR ".join(f'"{field}" IS NOT NULL' for field in FIELDS)
    return f"""WITH matches AS (
        SELECT cluster, regexp_replace(key, '^/[^/]+/', '') AS task_key, epoch_ms,
          regexp_match(data, '^((?:P1_|P0_|W0_|L1_|L2_)[A-Z0-9_]+|ENCODER_PROGRESS)(?: [a-z0-9-]+)? (.*)$') AS parts
        FROM "log"
        WHERE epoch_ms >= {int(start.timestamp() * 1000)} AND epoch_ms < {int(end.timestamp() * 1000)}
          AND {filter_jobs("key", owner)}
          AND (contains(data, 'P1_') OR contains(data, 'P0_') OR contains(data, 'W0_')
               OR contains(data, 'L1_') OR contains(data, 'L2_') OR contains(data, 'ENCODER_PROGRESS'))
    ), metrics AS (
        SELECT cluster, task_key, epoch_ms, array_element(parts, 1) AS event,
          array_element(parts, 2) AS payload FROM matches WHERE parts IS NOT NULL
    ), typed AS (
        SELECT cluster, task_key, epoch_ms, event,
          CASE WHEN regexp_like(payload, '^[0-9. -]+$') THEN payload ELSE NULL END AS numeric_values,
          {numeric}
        FROM metrics WHERE event IS NOT NULL
    )
    SELECT cluster, task_key, epoch_ms, event, numeric_values, {", ".join(f'"{field}"' for field in FIELDS)}
    FROM typed WHERE numeric_values IS NOT NULL OR {populated}"""


def capture(cli, name, owner, start, end, sink, failed):
    sql = query_scope(name, start, end, owner)
    with NamedTemporaryFile(mode="w+b") as part, NamedTemporaryFile(mode="w+b") as diagnostics:
        process = subprocess.run([cli, "query", "marin-cw", sql], stdout=part, stderr=diagnostics)
        if not process.returncode:
            part.seek(0)
            rows = sum(1 for line in part if line.startswith(b"{"))
            part.seek(0)
            shutil.copyfileobj(part, sink)
            return rows
        diagnostics.seek(0)
        err = diagnostics.read().decode(errors="replace").lower()
    if any(word in err for word in ("expired", "unauthorized", "unauthenticated", "access login")):
        raise SystemExit("FINELOG_CAPTURE_AUTH_UNAVAILABLE")
    if end - start >= timedelta(hours=2):
        middle = start + (end - start) / 2
        return capture(cli, name, owner, start, middle, sink, failed) + capture(
            cli, name, owner, middle, end, sink, failed
        )
    detail = "query_deadline" if "deadline" in err or "timed out" in err else "query_failed"
    failed[f"{start.isoformat()}/{end.isoformat()}"] = detail
    return 0


def export(cli, output, owner):
    result = {}
    for name in ("controller-jobs", "controller-scheduler", "process-log-metrics"):
        target = output / f"{name}.jsonl.gz"
        rows, failed = 0, {}
        with gzip.open(target, "wb") as compressed:
            for start, end in time_days():
                rows += capture(cli, name, owner, start, end, compressed, failed)
        result[name] = {"rows": rows, "unavailable_slices": failed, "bytes": target.stat().st_size}
        print("FINELOG_PROJECTION", name, json.dumps(result[name], sort_keys=True), flush=True)
    (output / "coverage.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli")
    parser.add_argument("output", type=Path)
    parser.add_argument("owner")
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9_-]+", args.owner) is None:
        raise ValueError("Invalid controller owner scope")
    args.output.mkdir(parents=True, exist_ok=True)
    export(args.cli, args.output, args.owner)


if __name__ == "__main__":
    main()
