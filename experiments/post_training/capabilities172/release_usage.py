# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit historical generation counters using only the pinned Snowball campaign records."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import click
from rigging.filesystem.buckets import filesystem_for

from . import release_rank

RECORD_LIMIT = 1 << 20


@dataclass(frozen=True)
class Window:
    digest: str
    status: str
    generated: int
    inference: str | None
    timing: dict | None
    coverage: int
    reasoning: int | None


def parse_record(raw: bytes, source: str, release: str) -> Window:
    """Reject unrelated records and preserve the distinction between missing counts and zero."""
    record = json.loads(raw)
    if record["results_path"] != source or record["run_id"] != source.split("/")[-2]:
        raise ValueError("Campaign record does not match result")
    if record["model"]["location"] != release or record["model"]["config"]["location"] != release:
        raise ValueError("Unexpected release model")
    metrics = record["inference_metrics"]
    count = metrics["generation_tokens"]
    if type(count) is not int or count < 0 or metrics["wall_time_seconds"] <= 0:
        raise ValueError("Invalid counter window")
    return Window(
        hashlib.sha256(raw).hexdigest(),
        record["status"],
        count,
        record["jobs"].get("inference"),
        record.get("timing"),
        len(record.get("coverage", {})),
        metrics.get("reasoning_tokens"),
    )


def read_record(source: str, release: str) -> Window:
    """Read the run metadata adjacent to a published result, without fetching its samples."""
    if not source.endswith("/results"):
        raise ValueError("Unexpected campaign layout")
    fs, path = filesystem_for(source.removesuffix("/results") + "/record.json")
    raw = fs.cat_file(path, end=RECORD_LIMIT)
    if len(raw) >= RECORD_LIMIT:
        raise ValueError("Unexpected campaign record size")
    return parse_record(raw, source, release)


def summary(windows: dict[str, Window]) -> dict:
    """Describe observed counter windows without assuming complete or unique requests."""
    jobs = Counter(w.inference for w in windows.values() if w.inference)
    return dict(
        snapshot=hashlib.sha256("".join(windows[k].digest for k in sorted(windows)).encode()).hexdigest(),
        by_status={
            status: sum(w.generated for w in windows.values() if w.status == status)
            for status in sorted({w.status for w in windows.values()})
        },
        known_inference_jobs=sum(jobs.values()),
        distinct_inference_jobs=len(jobs),
        with_timing=sum(bool(w.timing) for w in windows.values()),
        with_coverage=sum(w.coverage > 0 for w in windows.values()),
        with_reasoning_count=sum(w.reasoning is not None for w in windows.values()),
        tasks={k: dict(status=w.status, generated=w.generated) for k, w in windows.items()},
    )


@click.command()
@click.argument("directory", type=click.Path(path_type=Path, exists=True, file_okay=False))
def main(directory: Path):
    data = release_rank.tournament(directory)
    sources = {
        r["benchmark"]: r["source"]
        for r in release_rank.rows(directory / "baseline_cell_statistics.csv")
        if r["model"] == data.release
    }
    if len(set(sources.values())) != len(data.tasks):
        raise ValueError("Repeated result location")
    windows = {task: read_record(sources[task], data.release) for task in data.tasks}
    click.echo(json.dumps(summary(windows)))


if __name__ == "__main__":
    main()
