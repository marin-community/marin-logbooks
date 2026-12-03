# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inventory one maintained agentic source regionally before choosing source-disjoint splits."""

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from pydantic import ValidationError
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.transfer import copy
from taskcompendium.models import SCHEMA_VERSION, TaskSpec

SOURCE = "s3://marin-us-east-02a/marin/rl-data/inputs/swe-verified-task-spec-setup/2026.11.19.1"
SOURCE_SHA256 = "ae53e7a3678a3ef05c5364834644d8eefb5bdc258f78f3b4c4d316fa956a0192"
SOURCE_ROWS = 5608
REPOSITORY_FIELDS = ("repo", "repository", "github_repo", "repository_url")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-uri", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    fs, path = filesystem_for(SOURCE + "/agentic-train.parquet")
    manifest_fs, manifest_path = filesystem_for(SOURCE + "/manifest.json")
    manifest = json.loads(manifest_fs.cat(manifest_path))
    with tempfile.TemporaryDirectory(prefix="mochi-agentic-inventory-") as temporary:
        stage = Path(temporary)
        local = stage / "source.parquet"
        digest = hashlib.sha256()
        with fs.open(path, "rb") as source, local.open("wb") as target:
            while chunk := source.read(2**20):
                digest.update(chunk)
                target.write(chunk)
        if digest.hexdigest() != SOURCE_SHA256 or manifest["output_sha256"] != SOURCE_SHA256:
            raise ValueError("Sealed agentic source hash differs from the maintained recipe")
        parquet = pq.ParquetFile(local)
        if parquet.metadata.num_rows != SOURCE_ROWS:
            raise ValueError("Unexpected agentic source row count")
        rows = []
        versions = Counter()
        datasets = Counter()
        identities = Counter()
        invalid = Counter()
        errors = []
        for batch in parquet.iter_batches(batch_size=64, columns=["task_spec"]):
            for serialized in batch.column(0).to_pylist():
                payload = json.loads(serialized)
                version = str(payload.get("schema_version"))
                versions[version] += 1
                source = payload.get("source") or {}
                labels = payload.get("labels") or {}
                datasets[str(source.get("dataset"))] += 1
                identities[payload["id"]] += 1
                valid = True
                try:
                    TaskSpec.model_validate(payload)
                except ValidationError as error:
                    valid = False
                    invalid[version] += 1
                    if len(errors) < 3:
                        errors.append({"task_id": payload["id"], "error": str(error)[:2000]})
                rows.append(
                    {
                        "task_id": payload["id"],
                        "task_spec_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
                        "schema_version": version,
                        "valid_current_schema": valid,
                        "source": source,
                        "labels": labels,
                        "repository_fields": {
                            key: value
                            for group in [source, labels]
                            for key, value in group.items()
                            if key in REPOSITORY_FIELDS
                        },
                    }
                )
        result = {
            "source_uri": SOURCE,
            "source_sha256": SOURCE_SHA256,
            "rows": rows,
            "row_count": len(rows),
            "current_schema": SCHEMA_VERSION,
            "schema_counts": dict(versions),
            "invalid_current_schema": dict(invalid),
            "source_datasets": dict(datasets),
            "duplicate_task_ids": {k: v for k, v in identities.items() if v > 1},
            "validation_error_examples": errors,
            "explicit_repository_rows": sum(bool(row["repository_fields"]) for row in rows),
            "split_frozen": False,
            "baseline_failures_measured": False,
            "interpretation": (
                "Metadata inventory only; no source/repository independence or training admission is certified"
            ),
        }
        output = stage / "inventory.json"
        output.write_text(json.dumps(result, indent=2) + "\n")
        if output.stat().st_size > 64 * 2**20:
            raise ValueError("Metadata receipt exceeds64MiB")
        copy(str(output), args.output_uri.rstrip("/") + "/inventory.json")


if __name__ == "__main__":
    main()
