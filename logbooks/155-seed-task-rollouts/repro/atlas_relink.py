#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Map the v4 pool sources to live Atlas source ids and rewrite only the license data.

Follow-up to pipeline step 1 (marin-logbooks#155). The first pass matched a
hand-written table of nine Atlas ids. This pass matches every pool source by its
upstream repo id against the live Atlas catalog (every status: available, drifted,
pending, excluded and deprecated) and against the public Atlas payload, records
how each source matched, copies the license verdict and lineage from the matched
Atlas record and its receipt, and rewrites the license sidecar plus the license
columns of the existing assignments, shards and shard manifest. Shard composition
is never touched.

Run as an in-region Iris CPU job on cw-rno2a:

    uv run --no-project --with ./lib/finestore --with pyarrow --with fsspec \
        --with s3fs python logbooks/155-seed-task-rollouts/repro/atlas_relink.py \
        --revision <commit> --mode apply
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import logging
import re
import tempfile
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from atlas_catalog import (
    ATLAS_URL,
    CATALOG_ROOT,
    AtlasSource,
    atlas_source_from_record,
    catalog_index,
    fetch_public_atlas,
    match_pool_source,
    read_catalog_sources,
    sha256_bytes,
    summarize_receipt,
    utc_now,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("atlas_relink")

OUTPUT_PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
POOL_MANIFEST = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4/manifest.csv"

# The license columns this pass owns. Everything else keeps its value, so the
# shard composition the driver already reads is untouched.
SHARD_LICENSE_COLUMNS = {
    "atlas_source_id": "atlas_source_id",
    "atlas_source_status": "atlas_source_status",
    "atlas_match_method": "atlas_match_method",
    "task_license": "task_license",
    "license_lineage": "license_lineage_json",
}
ASSIGNMENT_LICENSE_COLUMNS = {
    "atlas_source_id": "atlas_source_id",
    "atlas_match_method": "atlas_match_method",
    "task_license": "task_license",
}
MANIFEST_LICENSE_FIELDS = {
    "atlas_source_id": "atlas_source_id",
    "task_license": "task_license",
    "license_lineage": "license_lineage_json",
}


def read_manifest(path: str) -> list[dict[str, str]]:
    fs, fs_path = fsspec.core.url_to_fs(path)
    with fs.open(fs_path, "rb") as handle:
        text = handle.read().decode("utf-8")
    return [row for row in csv.DictReader(io.StringIO(text)) if (row.get("status") or "").strip()]


def source_license_record(
    meta: dict[str, str],
    match: dict[str, Any],
    by_id: dict[str, AtlasSource],
    snapshot_id: str,
    api_snapshot_id: str | None,
) -> dict[str, Any]:
    """Build one sidecar row: the pool license plus the matched Atlas verdict and lineage."""
    matched: AtlasSource | None = match.get("atlas_source")
    license_record = match.get("atlas_license_source") or matched
    receipt = summarize_receipt(license_record.license_receipt if license_record else None)
    license_origin = license_record.id if license_record else None
    parent_id = match.get("atlas_parent")
    if matched is not None and not receipt["license_ids"] and parent_id and parent_id in by_id:
        parent = by_id[parent_id]
        parent_receipt = summarize_receipt(parent.license_receipt)
        if parent_receipt["license_ids"]:
            receipt = parent_receipt
            license_origin = parent.id
    pool_license = (meta.get("license") or "").strip()
    if receipt["license_ids"]:
        task_license = ", ".join(receipt["license_ids"])
        if license_origin == (matched.id if matched else None):
            license_source = "atlas_receipt"
        elif matched is None:
            license_source = "atlas_repo_receipt"
        else:
            license_source = "atlas_parent_receipt"
    else:
        task_license = pool_license
        license_source = "pool_license_no_atlas_entry" if matched is None else "pool_license_no_atlas_receipt"
    return {
        "source": meta["source"],
        "slug": meta["slug"],
        "repo": meta.get("repo") or "",
        "revision": meta.get("revision") or "",
        "agentic": (meta.get("agentic") or "").strip().lower() == "true",
        "livecheck_state": (meta.get("livecheck_state") or "").strip(),
        "pool_license": pool_license,
        "atlas_source_id": match["atlas_source_id"],
        "atlas_match_method": match["atlas_match_method"],
        "atlas_match_basis": match["atlas_match_basis"],
        "atlas_match_candidates": json.dumps(match["atlas_match_candidates"]),
        "atlas_near_miss_ids": json.dumps(match.get("atlas_near_misses", [])),
        "atlas_source_status": matched.status if matched else None,
        "atlas_data_restriction": matched.data_restriction if matched else None,
        "atlas_parent_source_id": parent_id,
        "atlas_license_source_id": license_origin,
        "atlas_license_verdict": receipt["verdict"],
        "atlas_license_ids": json.dumps(receipt["license_ids"]),
        "atlas_license_resolved_at": receipt["resolved_at"],
        "atlas_license_resolver_version": receipt["resolver_version"],
        "atlas_license_receipt_json": (
            json.dumps(receipt["receipt_json"], sort_keys=True) if receipt["receipt_json"] else None
        ),
        "license_lineage_json": json.dumps(receipt["lineage"], sort_keys=True) if receipt["lineage"] else None,
        "task_license": task_license,
        "license_source": license_source,
        "atlas_snapshot_id": snapshot_id,
        "atlas_api_snapshot_id": api_snapshot_id,
    }


def build_records(
    manifest_rows: list[dict[str, str]],
    catalog_rows: list[dict[str, Any]],
    catalog_meta: dict[str, Any],
    api_rows: list[dict[str, Any]],
    api_meta: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Match every pool source against the live Atlas payload plus the published catalog."""
    combined: dict[str, AtlasSource] = {}
    for item in [atlas_source_from_record(row, "api") for row in api_rows]:
        combined.setdefault(item.id, item)
    for item in [atlas_source_from_record(row, "catalog") for row in catalog_rows]:
        combined.setdefault(item.id, item)
    sources = sorted(combined.values(), key=lambda item: item.id)
    index = catalog_index(sources)
    by_id = dict(combined)
    records: list[dict[str, Any]] = []
    matches: list[dict[str, Any]] = []
    for meta in manifest_rows:
        match = match_pool_source(meta, index, by_id, sources)
        records.append(
            source_license_record(meta, match, by_id, catalog_meta["snapshot_id"], api_meta.get("snapshot_id"))
        )
        matches.append(
            {
                "source": meta["source"],
                "slug": meta["slug"],
                "repo": meta.get("repo") or "",
                "revision": meta.get("revision") or "",
                "atlas_source_id": match["atlas_source_id"],
                "atlas_match_method": match["atlas_match_method"],
                "atlas_match_basis": match["atlas_match_basis"],
                "atlas_match_candidates": match["atlas_match_candidates"],
                "atlas_near_misses": match.get("atlas_near_misses", []),
                "atlas_parent_source_id": match.get("atlas_parent"),
            }
        )
    by_source = {record["source"]: record for record in records}
    if len(by_source) != len(records):
        raise ValueError("Pool manifest repeats a source label")
    return records, matches


def match_summary(records: list[dict[str, Any]], api_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    mapped = [row for row in records if row["atlas_source_id"]]
    with_receipt = [row for row in records if row["atlas_license_verdict"]]
    summary = {
        "pool_sources": len(records),
        "mapped_sources": len(mapped),
        "mapped_with_atlas_receipt": len(with_receipt),
        "match_methods": dict(sorted(collections.Counter(row["atlas_match_method"] for row in records).items())),
        "license_sources": dict(sorted(collections.Counter(row["license_source"] for row in records).items())),
        "atlas_statuses": dict(
            sorted(collections.Counter(row["atlas_source_status"] or "none" for row in mapped).items())
        ),
    }
    if api_meta:
        summary["atlas_payload_rows"] = len(api_meta.get("sources") or [])
        summary["atlas_payload_counts"] = api_meta.get("counts") or {}
        summary["atlas_payload_snapshot_id"] = api_meta.get("snapshot_id")
    return summary


def print_match_table(records: list[dict[str, Any]]) -> None:
    summary = match_summary(records)
    log.info(
        "MAPPED %d of %d pool sources; %d carry an Atlas receipt; license sources %s",
        summary["mapped_sources"],
        summary["pool_sources"],
        summary["mapped_with_atlas_receipt"],
        summary["license_sources"],
    )
    log.info("METHODS %s", summary["match_methods"])
    log.info("STATUSES %s", summary["atlas_statuses"])
    log.info("LICENSE SOURCES %s", summary["license_sources"])
    for row in records:
        log.info(
            "SRC %-68s %-28s %-9s %-26s %s",
            row["slug"],
            row["atlas_match_method"],
            row["atlas_source_status"] or "-",
            row["task_license"][:26],
            row["atlas_source_id"] or "",
        )
        if row["atlas_match_candidates"] != "[]":
            log.info("    candidates: %s", row["atlas_match_candidates"])


def patch_table(table: pa.Table, by_source: dict[str, dict[str, Any]], columns: dict[str, str]) -> pa.Table:
    """Replace or add license columns of a table, keyed by its `source` column.

    `columns` maps each table column to the sidecar field that supplies it.
    """
    sources = table.column("source").to_pylist()
    missing = sorted({source for source in sources if source not in by_source})
    if missing:
        raise ValueError(f"Table names sources outside the pool manifest: {missing}")
    patched = {
        name: pa.array([by_source[source][field] for source in sources], type=pa.string())
        for name, field in columns.items()
    }
    names = list(table.column_names)
    fields = list(table.schema)
    arrays = []
    for name in names:
        arrays.append(patched.pop(name, table.column(name)))
    for name, array in patched.items():
        arrays.append(array)
        fields.append(pa.field(name, pa.string()))
    return pa.Table.from_arrays(arrays, schema=pa.schema(fields, metadata=table.schema.metadata))


def stream_column_digest(fs: Any, fs_path: str, columns: tuple[str, ...]) -> str:
    """Digest selected columns over every row, in order, without loading the table."""
    digest = hashlib.sha256()
    with fs.open(fs_path, "rb") as handle:
        parquet = pq.ParquetFile(handle)
        for group in range(parquet.num_row_groups):
            table = parquet.read_row_group(group, columns=list(columns))
            for name in columns:
                digest.update(name.encode())
                digest.update(b"\x00")
                for value in table.column(name).to_pylist():
                    digest.update(b"" if value is None else str(value).encode("utf-8"))
                    digest.update(b"\x1e")
    return digest.hexdigest()


def verify_shard_identity(old_table: pa.Table, new_table: pa.Table) -> None:
    for name in ("shard_id", "n_tasks", "task_keys_sha256", "source_slug"):
        if old_table.column(name).to_pylist() != new_table.column(name).to_pylist():
            raise ValueError(f"Shard column {name} changed in the license rewrite")
    if old_table.num_rows != new_table.num_rows:
        raise ValueError("Shard row count changed in the license rewrite")


def atlas_section(summary: dict[str, Any], catalog_meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "catalog_root": catalog_meta["catalog_root"],
        "catalog_snapshot_id": catalog_meta["snapshot_id"],
        "catalog_snapshot_created_at": catalog_meta["created_at"],
        "catalog_sources": catalog_meta["rows"],
        **summary,
        "method": (
            "Every pool source is matched by its upstream repo id against the live Atlas payload "
            "(https://atlas.oa.dev/api/sources, every row the public endpoint exposes: available, drifted "
            "and excluded) and the published curation catalog. The match uses the exact owner/name, the "
            "upstream subset or revision when one repository publishes several declarations, the "
            "declaration's name when it drops the owner and its origin matches, the upstream subset for hub "
            "repositories such as TaskTrove, or an explicit release mapping with its evidence. Candidate "
            "lists and collapsed parent ids are recorded. The verdict and lineage are copied from the Atlas "
            "record's receipt, never re-derived; a repo whose declarations share one receipt supplies that "
            "receipt even when the pool subset does not distinguish them. A source with no Atlas receipt "
            "keeps the pool LICENSE and a null verdict. The public endpoint does not expose the pending, "
            "excluded and deprecated rows it counts, so a source that is absent from it cannot be checked."
        ),
    }


def rewrite_readme(text: str, summary: dict[str, Any], catalog_meta: dict[str, Any]) -> str:
    section = (
        "## Atlas licenses\n\n"
        f"{summary['mapped_sources']} of {summary['pool_sources']} pool sources map to an Atlas source id "
        f"({summary.get('atlas_payload_rows', 0)} rows in the live Atlas payload at snapshot "
        f"`{summary.get('atlas_payload_snapshot_id')}`, plus {catalog_meta['rows']} admitted declarations in "
        f"the published catalog). {summary['mapped_with_atlas_receipt']} mapped sources carry an Atlas receipt. "
        f"Match methods: {summary['match_methods']}. Atlas statuses of mapped sources: "
        f"{summary['atlas_statuses']}. The live payload reports {summary.get('atlas_payload_counts')} over "
        "every status and does not expose the pending, excluded and deprecated rows it counts, so a source "
        "absent from the payload cannot be checked further.\n\n"
        "Matching is by upstream repo id (see `atlas_catalog.py`): the exact owner/name, the upstream subset "
        "or revision when one repository publishes several Atlas declarations, the declaration name when it "
        "drops the owner, the upstream subset for a hub repository such as TaskTrove, or an explicit release "
        "mapping with its evidence. Candidate lists and collapsed parent ids are recorded per source. A repo "
        "whose declarations share one receipt supplies that receipt even when the pool subset does not "
        "distinguish them. Each source's method, basis and candidates are in `sources_license.parquet` and "
        "`atlas/pool_source_matches.json`. The verdict and lineage are copied from the Atlas receipt, never "
        "re-derived. A source with no Atlas entry, or whose Atlas entry has no receipt, carries the pool's "
        "own `LICENSE` with a null verdict.\n\n"
    )
    pattern = re.compile(r"## Atlas licenses\n.*?(?=## )", re.DOTALL)
    if not pattern.search(text):
        raise ValueError("The published README has no Atlas licenses section to rewrite")
    return pattern.sub(section, text, count=1)


def apply(args: argparse.Namespace) -> None:
    log.info("Reading the pool manifest %s", args.pool_manifest)
    manifest_rows = read_manifest(args.pool_manifest)
    log.info("Reading the live Atlas catalog %s", args.catalog_root)
    catalog_rows, catalog_meta = read_catalog_sources(args.catalog_root)
    log.info("Catalog snapshot %s has %d declarations", catalog_meta["snapshot_id"], len(catalog_rows))
    api_rows, api_raw, api_meta = fetch_public_atlas(args.atlas_url)
    log.info("Public Atlas payload has %d rows", len(api_rows))
    records, matches = build_records(manifest_rows, catalog_rows, catalog_meta, api_rows, api_meta)
    summary = match_summary(records, api_meta)
    print_match_table(records)
    if summary["mapped_sources"] < 9:
        raise ValueError(f"Mapping regressed: {summary['mapped_sources']} sources, the first pass had 9")

    by_source = {record["source"]: record for record in records}
    fs_out, _ = fsspec.core.url_to_fs(args.output_prefix)
    _, shards_rel = fsspec.core.url_to_fs(f"{args.output_prefix}/shards.parquet")
    assignments_rel = f"{args.output_prefix}/assignments.parquet"
    _, assignments_path = fsspec.core.url_to_fs(assignments_rel)

    with tempfile.TemporaryDirectory(prefix="atlas_relink_") as tmp:
        tmp_path = Path(tmp)

        # Back up the current artifacts before touching them, so a failed rewrite
        # leaves the published manifest recoverable.
        for name in ("shards.parquet", "assignments.parquet", "shard_manifest.json", "pool_audit.json", "README.md"):
            backup = f"{args.output_prefix}/atlas/backup/{name}"
            fs_out.copy(f"{args.output_prefix}/{name}", backup)
            log.info("Backed up %s", backup)

        shard_digest_before = stream_column_digest(fs_out, shards_rel, ("shard_id", "n_tasks", "task_keys_sha256"))
        assignment_digest_before = stream_column_digest(
            fs_out, assignments_path, ("pool_task_key", "teacher", "shard_id")
        )

        shards_table = pq.read_table(fs_out.open(shards_rel), memory_map=False)
        new_shards = patch_table(shards_table, by_source, SHARD_LICENSE_COLUMNS)
        verify_shard_identity(shards_table, new_shards)
        shards_path = tmp_path / "shards.parquet"
        pq.write_table(new_shards, shards_path, compression="zstd")
        shards_sha256 = sha256_bytes(shards_path.read_bytes())
        log.info("Patched %d shard rows", new_shards.num_rows)

        assignments_path_local = tmp_path / "assignments.parquet"
        with fs_out.open(assignments_path, "rb") as source, assignments_path_local.open("wb") as sink:
            parquet = pq.ParquetFile(source)
            writer: pq.ParquetWriter | None = None
            rows = 0
            try:
                for group in range(parquet.num_row_groups):
                    table = parquet.read_row_group(group)
                    patched = patch_table(table, by_source, ASSIGNMENT_LICENSE_COLUMNS)
                    if writer is None:
                        writer = pq.ParquetWriter(sink, patched.schema, compression="zstd")
                    writer.write_table(patched)
                    rows += patched.num_rows
            finally:
                if writer is not None:
                    writer.close()
        log.info("Patched %d assignment rows", rows)
        if rows == 0:
            raise ValueError("Assignments rewrite produced no rows")

        sidecar_table = pa.Table.from_pylist(records)
        sidecar_path = tmp_path / "sources_license.parquet"
        pq.write_table(sidecar_table, sidecar_path, compression="zstd")

        sidecar_json = {
            "atlas": atlas_section(summary, catalog_meta),
            "sources": [
                {
                    "source": record["source"],
                    "slug": record["slug"],
                    "atlas_source_id": record["atlas_source_id"],
                    "atlas_match_method": record["atlas_match_method"],
                    "atlas_source_status": record["atlas_source_status"],
                    "task_license": record["task_license"],
                    "license_source": record["license_source"],
                }
                for record in records
            ],
        }
        sidecar_json_path = tmp_path / "license_by_source.json"
        sidecar_json_path.write_text(json.dumps(sidecar_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        # Upload the replacements, then verify the composition digests survive.
        for local, name in (
            (shards_path, "shards.parquet"),
            (assignments_path_local, "assignments.parquet"),
            (sidecar_path, "sources_license.parquet"),
            (sidecar_json_path, "license_by_source.json"),
        ):
            fs_out.put_file(str(local), f"{args.output_prefix}/{name}")
            log.info("Wrote %s", f"{args.output_prefix}/{name}")

        shard_digest_after = stream_column_digest(fs_out, shards_rel, ("shard_id", "n_tasks", "task_keys_sha256"))
        assignment_digest_after = stream_column_digest(
            fs_out, assignments_path, ("pool_task_key", "teacher", "shard_id")
        )
        if shard_digest_after != shard_digest_before:
            raise ValueError("Shard composition changed: shard ids or task-key digests differ")
        if assignment_digest_after != assignment_digest_before:
            raise ValueError("Assignment coverage changed: (task, teacher, shard) rows differ")

        # Shard manifest: license fields only, same rows and order.
        manifest_json = json.loads(fs_out.cat(f"{args.output_prefix}/shard_manifest.json"))
        patched_rows = 0
        for row in manifest_json["shard_rows"]:
            record = by_source[row["source"]]
            for field, source_field in MANIFEST_LICENSE_FIELDS.items():
                row[field] = record[source_field]
            patched_rows += 1
        if patched_rows != new_shards.num_rows:
            raise ValueError("Shard manifest row count differs from shards.parquet")
        manifest_json["atlas"] = atlas_section(summary, catalog_meta)
        manifest_json["sources_license_parquet"] = f"{args.output_prefix}/sources_license.parquet"
        manifest_json["license_by_source"] = f"{args.output_prefix}/license_by_source.json"
        manifest_json.setdefault("shards", {})["parquet_sha256"] = shards_sha256
        manifest_path = tmp_path / "shard_manifest.json"
        manifest_path.write_text(json.dumps(manifest_json, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        fs_out.put_file(str(manifest_path), f"{args.output_prefix}/shard_manifest.json")

        audit = json.loads(fs_out.cat(f"{args.output_prefix}/pool_audit.json"))
        audit["generated_at_license_relink"] = utc_now()
        audit["licenses"] = atlas_section(summary, catalog_meta)
        audit["source_licenses"] = records
        audit["atlas_license_mapping_generated_at"] = utc_now()
        audit["shards"]["parquet_sha256"] = shards_sha256
        audit_path = tmp_path / "pool_audit.json"
        audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        fs_out.put_file(str(audit_path), f"{args.output_prefix}/pool_audit.json")

        readme = fs_out.cat(f"{args.output_prefix}/README.md").decode("utf-8")
        readme_path = tmp_path / "README.md"
        readme_path.write_text(rewrite_readme(readme, summary, catalog_meta), encoding="utf-8")
        fs_out.put_file(str(readme_path), f"{args.output_prefix}/README.md")

        catalog_dump = tmp_path / "catalog_sources.json"
        catalog_dump.write_text(
            json.dumps({"meta": catalog_meta, "sources": catalog_rows}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        fs_out.put_file(str(catalog_dump), f"{args.output_prefix}/atlas/catalog_sources.json")
        match_dump = tmp_path / "pool_source_matches.json"
        match_dump.write_text(json.dumps({"matches": matches}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        fs_out.put_file(str(match_dump), f"{args.output_prefix}/atlas/pool_source_matches.json")
        api_path = tmp_path / "api_sources.json"
        api_path.write_bytes(api_raw)
        fs_out.put_file(str(api_path), f"{args.output_prefix}/atlas/api_sources.json")

    log.info(
        "RELINK_OK mapped=%d/%d with_receipt=%d license_sources=%s methods=%s",
        summary["mapped_sources"],
        summary["pool_sources"],
        summary["mapped_with_atlas_receipt"],
        summary["license_sources"],
        summary["match_methods"],
    )
    log.info(
        "COMPOSITION shard_digest=%s assignment_digest=%s",
        shard_digest_after[:16],
        assignment_digest_after[:16],
    )


def discover(args: argparse.Namespace) -> None:
    manifest_rows = read_manifest(args.pool_manifest)
    catalog_rows, catalog_meta = read_catalog_sources(args.catalog_root)
    api_rows, api_raw, api_meta = fetch_public_atlas(args.atlas_url)
    records, matches = build_records(manifest_rows, catalog_rows, catalog_meta, api_rows, api_meta)
    print_match_table(records)
    log.info("CATALOG STATUSES %s", dict(sorted(collections.Counter(row["status"] for row in catalog_rows).items())))
    fs_out, _ = fsspec.core.url_to_fs(args.output_prefix)
    with tempfile.TemporaryDirectory(prefix="atlas_relink_") as tmp:
        tmp_path = Path(tmp)
        for name, payload in (
            ("catalog_sources.json", {"meta": catalog_meta, "sources": catalog_rows}),
            ("pool_source_matches.json", {"matches": matches, "license_rows": records}),
        ):
            path = tmp_path / name
            path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            fs_out.put_file(str(path), f"{args.output_prefix}/atlas/{name}")
            log.info("Wrote %s/atlas/%s", args.output_prefix, name)
        api_path = tmp_path / "api_sources.json"
        api_path.write_bytes(api_raw)
        fs_out.put_file(str(api_path), f"{args.output_prefix}/atlas/api_sources.json")
    log.info("DISCOVER_OK mapped=%d of %d", len([row for row in records if row["atlas_source_id"]]), len(records))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("discover", "apply"), default="discover")
    parser.add_argument("--pool-manifest", default=POOL_MANIFEST)
    parser.add_argument("--output-prefix", default=OUTPUT_PREFIX)
    parser.add_argument("--catalog-root", default=CATALOG_ROOT)
    parser.add_argument("--atlas-url", default=ATLAS_URL)
    parser.add_argument("--revision", required=True, help="Git revision of this script's branch")
    args = parser.parse_args()
    log.info("Mode %s at revision %s", args.mode, args.revision)
    if args.mode == "discover":
        discover(args)
    else:
        apply(args)


if __name__ == "__main__":
    main()
