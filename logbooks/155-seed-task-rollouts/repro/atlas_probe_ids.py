#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Sample task ids for the pool sources whose Atlas declaration is ambiguous."""

import logging

import fsspec
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")

FILTERED = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/seed_tasks.filtered.parquet"
SOURCES = ("Goedel", "Nemotron Cascade", "Math TIR", "ProofNet")


def main() -> None:
    fs, path = fsspec.core.url_to_fs(FILTERED)
    with fs.open(path, "rb") as handle:
        table = pq.read_table(handle, columns=["TASK_ID", "SOURCE", "REVISION"])
    task_ids = table.column("TASK_ID").to_pylist()
    sources = table.column("SOURCE").to_pylist()
    revisions = table.column("REVISION").to_pylist()
    seen = {}
    for source, task_id, revision in zip(sources, task_ids, revisions, strict=True):
        if any(source.startswith(prefix) for prefix in SOURCES):
            bucket = seen.setdefault(source, {"ids": [], "revisions": set()})
            if len(bucket["ids"]) < 8:
                bucket["ids"].append(task_id)
            bucket["revisions"].add(revision)
    for source, bucket in sorted(seen.items()):
        log.info("SOURCE %s revisions=%s", source, sorted(bucket["revisions"]))
        for task_id in bucket["ids"]:
            log.info("  %s", task_id)


if __name__ == "__main__":
    main()
