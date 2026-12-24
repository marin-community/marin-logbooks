# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare group completion, initial FineStore writes and batch delivery on the two Switch runs."""

import io
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import click
import fsspec
import pyarrow.parquet as pq
from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE
from finestore.rl.run_records import run_records_root

GROUPS = 128
REPETITIONS = 4
UPDATES = 25
ORDINARY = tuple(k for k in range(2, UPDATES) if k != 13)
TIMING_COLUMNS = ("native_uid", "policy_step", "group_id", "repetition_index", "retry_index", "finished_at_ms")


@dataclass(frozen=True)
class Delivery:
    batch: int
    recorded: float
    dwell: float


@dataclass(frozen=True)
class Group:
    group_id: str
    finished: float
    delivery: Delivery


@dataclass(frozen=True)
class Shard:
    group_id: str
    writer: str
    modified: float


def deliveries(path: Path, child: str, execution: str) -> dict[tuple[str, int], Delivery]:
    """Read a single execution's raw Finelog disposition export with its original event timestamps."""
    result = {}
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        if entry["job_id"] != child or entry["execution_id"] != execution:
            raise ValueError("Wrong job or execution in disposition file")
        if json.loads(entry["attributes_json"])["disposition"] != "consumed":
            continue
        body = json.loads(entry["body_json"])
        key = body["uid"], body["rollout_policy_step"]
        dwell = body["dwell_seconds"]
        if key in result or body["trajectory_count"] != REPETITIONS or not math.isfinite(dwell) or dwell < 0:
            raise ValueError(f"Invalid or duplicate disposition for {key}")
        result[key] = Delivery(body["batch_id"], entry["timestamp_ms"] / 1000, dwell)
    if Counter(d.batch for d in result.values()) != {k: GROUPS for k in range(1, UPDATES + 1)}:
        raise ValueError("Expected 128 consumed groups per Switch update")
    return result


def matched_groups(events: dict[tuple[str, int], Delivery], rows: Iterable[dict]) -> list[Group]:
    """Match on the leased policy version, which can differ from the update that consumed it."""
    attempts = defaultdict(list)
    for row in rows:
        attempts[row["native_uid"], row["policy_step"]].append(row)
    groups = []
    seen = set()
    for key, event in events.items():
        records = attempts[key]
        leases = {r["group_id"] for r in records}
        copies = sorted((r["retry_index"], r["repetition_index"]) for r in records)
        if len(leases) != 1 or leases & seen or copies != [(0, i) for i in range(REPETITIONS)]:
            raise ValueError(f"Missing, retried or ambiguous consumed group for {key}")
        seen.update(leases)
        groups.append(Group(leases.pop(), max(r["finished_at_ms"] for r in records) / 1000, event))
    return groups


def initial_shards(root: str, attempt: str, first: list[Group]) -> list[Shard]:
    """Find the four workers' original objects. Compacted replacements have different storage clocks."""
    fs, prefix = fsspec.core.url_to_fs(f"{root}/data/{ROLLOUT_ATTEMPTS_TABLE}")
    # Bound the read to a few MB around the first update. Fail closed if any originals are gone.
    low = min(g.finished for g in first) - 2
    high = max(g.delivery.recorded for g in first) + 2
    files = [
        info
        for info in fs.find(prefix, detail=True).values()
        if "/g=0/" in info["name"] and low <= info["LastModified"].timestamp() <= high
    ]
    if sum(info["size"] for info in files) > 16 * 1024**2:
        raise ValueError("Unexpectedly large first batch shard set")
    wanted = {g.group_id: g.finished for g in first}

    def read(info: dict) -> Shard | None:
        name = info["name"]
        reader = pq.ParquetFile(io.BytesIO(fs.cat_file(name)))
        rows = reader.read(
            columns=["attempt_id", "phase", "group_id", "finished_at_ms", "repetition_index", "retry_index"]
        ).to_pylist()
        keys = {(r["attempt_id"], r["phase"], r["group_id"]) for r in rows}
        if len(keys) != 1:
            raise ValueError("Expected one physical group per original attempt shard")
        run, phase, group_id = keys.pop()
        if run != attempt or phase != "train" or group_id not in wanted:
            return None
        if (
            sorted((r["retry_index"], r["repetition_index"]) for r in rows) != [(0, i) for i in range(REPETITIONS)]
            or max(r["finished_at_ms"] for r in rows) / 1000 != wanted[group_id]
        ):
            raise ValueError("Physical and logical records disagree")
        writer = name.split("/w=")[1].split("/")[0]
        return Shard(group_id, writer, info["LastModified"].timestamp())

    with ThreadPoolExecutor(max_workers=5) as pool:
        return [record for record in pool.map(read, files) if record is not None]


def _span(values: list[float]) -> float:
    return max(values) - min(values)


def comparison(groups: list[Group], shards: list[Shard]) -> dict:
    """Separate the event clock, buffer dwell and storage spans. All reported times are seconds."""
    batches = defaultdict(list)
    for g in groups:
        batches[g.delivery.batch].append(g)
    first = {g.group_id: g for g in batches[1]}
    if Counter(s.group_id for s in shards) != Counter(first.keys()):
        raise ValueError("Missing or duplicate original shard for a consumed lease")
    by_writer = defaultdict(list)
    for shard in shards:
        by_writer[shard.writer].append(shard)
    writers = []
    for items in by_writer.values():
        writers.append(
            {
                "groups": len(items),
                "finish_span": _span([first[s.group_id].finished for s in items]),
                "storage_span": _span([s.modified for s in items]),
            }
        )

    def delay(batch: list[Group]) -> float:
        return min(g.delivery.recorded for g in batch) - max(g.finished for g in batch)

    latest = max(g.finished for g in batches[1])
    last_file = max(s.modified for s in shards)
    ordinary = [delay(batches[k]) for k in ORDINARY]
    return {
        "consumed": len(groups),
        "first_finish_span": _span([g.finished for g in batches[1]]),
        "first_storage_span": _span([s.modified for s in shards]),
        "first_dwell_span": _span([g.delivery.dwell for g in batches[1]]),
        "first_finish_to_event": delay(batches[1]),
        "first_finish_to_storage": last_file - latest,
        "first_storage_to_event": min(g.delivery.recorded for g in batches[1]) - last_file,
        "first_median_group_finish_to_storage": median(s.modified - first[s.group_id].finished for s in shards),
        "first_writers": sorted(writers, key=lambda x: x["storage_span"]),
        "ordinary_finish_to_event_median": median(ordinary),
        "ordinary_finish_to_event_range": [min(ordinary), max(ordinary)],
        "largest_event_span": max(_span([g.delivery.recorded for g in batch]) for batch in batches.values()),
    }


@click.command()
@click.option("--exports", required=True)
@click.option("--attempt", required=True)
@click.option("--child", required=True)
@click.option("--execution", required=True)
@click.option("--dispositions", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
def main(exports: str, attempt: str, child: str, execution: str, dispositions: Path) -> None:
    """Print timing comparisons for a Switch run whose original generation-zero files still exist."""
    if not child.endswith("-" + attempt):
        raise click.ClickException("Use the native attempt of the same child as the disposition export")
    events = deliveries(dispositions, child, execution)
    root = run_records_root(exports)
    view = ReadView(root)
    with closing(
        view.iter_rows(
            ROLLOUT_ATTEMPTS_TABLE,
            columns=list(TIMING_COLUMNS),
            where=[("attempt_id", "==", attempt), ("phase", "==", "train")],
        )
    ) as rows:
        groups = matched_groups(events, rows)
    shards = initial_shards(root, attempt, [g for g in groups if g.delivery.batch == 1])
    click.echo(json.dumps(comparison(groups, shards), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
