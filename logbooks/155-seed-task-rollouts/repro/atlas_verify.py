#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify the license-only rewrite of the pool manifest."""

import collections
import hashlib
import json
import logging

import fsspec
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("verify")

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"


def shard_digest(table) -> str:
    digest = hashlib.sha256()
    for name in ("shard_id", "n_tasks", "task_keys_sha256"):
        for value in table.column(name).to_pylist():
            digest.update(f"{name}={value}\x1e".encode())
    return digest.hexdigest()


def main() -> None:
    fs, _ = fsspec.core.url_to_fs(PREFIX)
    fs_path = PREFIX.split("/", 3)[3]
    with fs.open(f"{fs_path}/sources_license.parquet", "rb") as handle:
        sidecar = pq.read_table(handle).to_pylist()
    log.info("sources_license rows: %d", len(sidecar))
    for row in sidecar:
        if row["atlas_source_id"] or row["atlas_license_verdict"]:
            log.info(
                "MAPPED %-52s %-24s %-9s %-26s %-22s parent=%s",
                row["slug"],
                row["atlas_match_method"],
                row["atlas_source_status"],
                row["task_license"],
                row["license_source"],
                row["atlas_parent_source_id"],
            )
    log.info(
        "license sources: %s",
        dict(sorted(collections.Counter(row["license_source"] for row in sidecar).items())),
    )

    with fs.open(f"{fs_path}/shards.parquet", "rb") as handle:
        shards = pq.read_table(handle)
    with fs.open(f"{fs_path}/atlas/backup/shards.parquet", "rb") as handle:
        old_shards = pq.read_table(handle)
    if shard_digest(shards) != shard_digest(old_shards):
        raise ValueError("shard composition differs from the backup")
    log.info("shard composition identical to the backup (%d rows)", shards.num_rows)
    log.info(
        "shard atlas ids: %s",
        dict(
            sorted(collections.Counter(shards.column("atlas_source_id").to_pylist()).items(), key=lambda kv: str(kv[0]))
        ),
    )
    log.info(
        "shard task licenses: %s",
        dict(sorted(collections.Counter(shards.column("task_license").to_pylist()).items())),
    )
    log.info(
        "shard rows with match method: %s",
        dict(sorted(collections.Counter(shards.column("atlas_match_method").to_pylist()).items())),
    )

    manifest = json.loads(fs.cat(f"{fs_path}/shard_manifest.json"))
    log.info("shard_manifest rows: %d atlas: %s", len(manifest["shard_rows"]), manifest["atlas"])
    audit = json.loads(fs.cat(f"{fs_path}/pool_audit.json"))
    log.info("audit licenses: %s", {k: audit["licenses"][k] for k in ("mapped_sources", "match_methods")})
    readme = fs.cat(f"{fs_path}/README.md").decode()
    index = readme.index("## Atlas licenses")
    log.info("README atlas section: %s", readme[index : index + 700])
    sizes = {name: fs.info(f"{fs_path}/{name}")["size"] for name in ("shards.parquet", "assignments.parquet")}
    log.info("sizes: %s", sizes)
    log.info("VERIFY_OK")


if __name__ == "__main__":
    main()
