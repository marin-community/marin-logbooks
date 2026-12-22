#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Probe the Atlas cross-source dedup map for the pool's upstream repos."""

import json
import logging
import re
import sys
import urllib.request

import fsspec
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("probe")


def norm(value):
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def main() -> None:
    request = urllib.request.Request("https://atlas.oa.dev/api/status", headers={"User-Agent": "marin-atlas-relink/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        status = json.loads(response.read())
    log.info("status: %s", {k: v for k, v in status.items() if k != "dedup_map_uri"})
    uri = status["dedup_map_uri"]
    log.info("dedup map: %s", uri)
    fs, path = fsspec.core.url_to_fs(uri)
    with fs.open(path, "rb") as handle:
        table = pq.read_table(handle)
    log.info("columns: %s rows: %d", table.column_names, table.num_rows)
    columns = {name: table.column(name).to_pylist() for name in table.column_names}
    for name, values in columns.items():
        sample = [value for value in values[:3]]
        log.info("  %s sample=%s", name, sample)
    ids = set()
    for name in table.column_names:
        if "source" in name and "id" in name:
            ids.update(value for value in columns[name] if isinstance(value, str))
    log.info("distinct source ids in the map: %d", len(ids))
    with open("logbooks/155-seed-task-rollouts/repro/sources.json") as handle:
        pool = json.load(handle)
    for source in pool:
        keys = [norm(source["repo"]), norm(source["slug"].replace("tasktrove_", "")), norm(source["label"])]
        hits = [source_id for source_id in ids if any(key and key in norm(source_id) for key in keys)]
        if hits:
            log.info("PROBE %-62s -> %s", source["slug"], sorted(hits)[:6])


if __name__ == "__main__":
    sys.exit(main())
