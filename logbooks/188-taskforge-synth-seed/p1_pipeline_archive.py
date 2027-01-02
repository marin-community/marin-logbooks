# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Plan, scrub, pack and index Taskforge #188 pipeline artifacts in-region."""

import argparse
import heapq
import json
import os
import re
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import pyarrow as pa
import zstandard
from botocore.exceptions import ClientError
from iris.cluster.types import TaskAttempt
from p1_pipeline_archive_census import s3_client
from p1_pipeline_archive_scrub import OmitPayload, archive_member, metrics_only, prohibited_path, sanitize_payload
from p1_seal_hf_archive import BUFFER, checksum, cleaned_text

MEBIBYTE = 1024**2
SHARD_BYTES = 512 * MEBIBYTE
SHARD_OBJECTS = 5000
FETCH_WORKERS = 6
STAGES = {
    "sources": "Source rows, prompts, generator inputs and generation policy",
    "candidates": "Drafts, candidates, revisions, submissions and dedup decisions",
    "judgments": "Judge, grader, verifier, screening, QC and audit evidence",
    "rollouts": "Author, counterpart, screening and pilot rollouts and transcripts",
    "ledgers": "Manifests, ledgers, status, outcomes and receipts",
    "metrics": "Pipeline and process metrics",
    "other": "Pair-screening receipts, seed assets and other retained evidence",
}
INVALID_MEMBER = re.compile(r"[\x00-\x1f\x7f]")
FORMAT_ERRORS = (pa.ArrowInvalid, tarfile.TarError, zstandard.ZstdError)


def locator(uri):
    value = urlsplit(uri)
    if value.scheme != "s3":
        raise ValueError("The regional archive requires explicit S3 locators")
    return {"Bucket": value.netloc, "Key": value.path.lstrip("/")}


def read_json(s3, uri):
    with s3.get_object(**locator(uri))["Body"] as stream:
        return json.load(stream)


def put_json(s3, uri, value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    s3.put_object(**locator(uri), Body=data, ContentType="application/json")
    return sha256(data).hexdigest()


def stage_of(name):
    path = PurePosixPath(name.lower())
    base = path.name
    if metrics_only(name) or any(word in base for word in ("metric", "telemetry", "histogram", "latency")):
        return "metrics"
    if (
        any(word in base for word in ("rollout", "transcript", "trace", "conversation", "events.jsonl"))
        or (set(path.parts) & {"turns", "rollouts", "attempts", "transcripts", "trajectories", "samples"})
        or re.fullmatch(r"\d{12}\.jsonl", base)
    ):
        return "rollouts"
    if base.startswith("sandbox-samples"):
        return "rollouts"
    if any(
        word in base
        for word in (
            "judg",
            "grad",
            "oracle",
            "verifier",
            "control",
            "audit",
            "decon",
            "qc",
            "verdict",
            "evidence",
            "screen-result",
            "holdout",
            "calibration",
        )
    ) or set(path.parts) & {"evidence", "workspace-evidence", "controls", "evaluations", "grader-results"}:
        return "judgments"
    if any(
        word in base for word in ("ledger", "status", "receipt", "outcome", "roster", "index", "catalog", "manifest")
    ):
        return "ledgers"
    if (
        path.suffix in {".cif", ".pdb"}
        or any(
            word in base
            for word in (
                "seed",
                "input",
                "source",
                "config",
                "brief",
                "prompt",
                "selection",
                "census",
                "documents",
                "policy",
            )
        )
        or set(path.parts) & {"seeds", "seed-qualification", "inputs", "staged-inputs", "materials"}
    ):
        return "sources"
    if (
        any(
            word in base
            for word in (
                "candidate",
                "workpiece",
                "proposal",
                "draft",
                "snapshot",
                "submission",
                "reject",
                "dedup",
                "superseded",
            )
        )
        or path.suffix == ".tar"
    ):
        return "candidates"
    return "other"


def all_version_rows(s3, source):
    args = locator(source)
    bucket, prefix = args["Bucket"], args["Key"].rstrip("/") + "/"
    try:
        mode = s3.get_bucket_versioning(Bucket=bucket).get("Status", "Unversioned")
    except ClientError as error:
        if error.response["Error"]["Code"] not in {"AccessDenied", "Forbidden", "NotImplemented"}:
            raise
        mode = "Unknown"
    if mode == "Unversioned":
        return mode, [], 0
    previous, deletes = [], 0
    for page in s3.get_paginator("list_object_versions").paginate(Bucket=bucket, Prefix=prefix):
        deletes += len(page.get("DeleteMarkers", ()))
        for row in page.get("Versions", ()):
            name = row["Key"].removeprefix(prefix)
            if row["IsLatest"] or name.endswith("/") or name.startswith("archive-full-"):
                continue
            previous.append(
                [
                    name,
                    row["Size"],
                    row["ETag"].strip('"'),
                    row["LastModified"].isoformat(),
                    row["VersionId"],
                ]
            )
    return mode, previous, deletes


def identify_prior(s3, source, rows):
    records = {}
    for name, *_ in rows:
        if not re.search(r"(?:issue[^/]*inventory|inventory[^/]*issue)\.json$", name):
            continue
        previous = read_json(s3, f"{source}/{name}")
        if not isinstance(previous.get("objects"), list) or not all(
            isinstance(row, dict) and "path" in row and "status" in row for row in previous["objects"]
        ):
            continue
        records.update({row["path"]: row["sha256"] for row in previous["objects"] if row["status"] == "verified"})
    return records


def safe_payload_name(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or INVALID_MEMBER.search(name):
        raise ValueError("Unsafe relative object name in the regional census")
    return cleaned_text(name)


def grouped_shards(rows):
    for stage, group in sorted(rows.items()):
        part, size, batch = 0, 0, []
        for obj in group:
            if batch and (size + obj[1] > SHARD_BYTES or len(batch) >= SHARD_OBJECTS):
                yield stage, part, size, batch
                part, size, batch = part + 1, 0, []
            size += obj[1]
            batch.append(obj)
        if batch:
            yield stage, part, size, batch


def plan(s3, census_uri, output, workers):
    census = read_json(s3, census_uri)
    source = census["source"]
    mode, versions, deletes = all_version_rows(s3, source)
    prior = identify_prior(s3, source, census["objects"])
    stage_rows = defaultdict(list)
    dispositions = Counter()
    largest = heapq.nlargest(10, census["objects"], key=lambda r: r[1])
    unknown_examples = []
    for obj in sorted(census["objects"] + versions, key=lambda r: (r[0], r[3])):
        name = obj[0]
        safe_payload_name(name)
        if prohibited_path(name):
            dispositions["prohibited_path"] += 1
        if stage_of(name) == "other" and len(unknown_examples) < 16:
            unknown_examples.append("/".join(PurePosixPath(name).parts[-3:]))
        stage_rows[stage_of(name)].append(obj)
    unsigned = {stage: {"objects": len(v), "source_bytes": sum(r[1] for r in v)} for stage, v in stage_rows.items()}
    partitions = [(0, index, []) for index in range(workers)]
    for stage, part, size, rows in sorted(grouped_shards(stage_rows), key=lambda entry: -entry[2]):
        cost, index, work = heapq.heappop(partitions)
        work.append({"stage": stage, "part": part, "bytes": size, "objects": rows})
        heapq.heappush(partitions, (cost + size + len(rows) * 60_000, index, work))
    partitions = sorted(partitions, key=lambda item: item[1])
    stage_shards = Counter()
    for _, index, work in partitions:
        for shard in work:
            stage_shards[shard["stage"]] += 1
        put_json(
            s3,
            f"{output}/plans/{index:03d}.json",
            {
                "source": source,
                "shards": work,
                "prior": prior,
            },
        )
    summary = {
        "source": source,
        "workers": workers,
        "stages": unsigned,
        "shards": stage_shards,
        "version_mode": mode,
        "older_object_versions": len(versions),
        "delete_markers": deletes,
        "prior_issue_objects": len(prior),
        "dispositions": dispositions,
        "largest_object_bytes": [row[1] for row in largest],
        "other_examples": [cleaned_text(name) for name in unknown_examples],
        "top_other_parent_names": (
            Counter(PurePosixPath(row[0]).parent.name for row in stage_rows["other"]).most_common(20)
        ),
        "top_level_prefixes": Counter(row[0].split("/", 1)[0] for row in census["objects"]),
    }
    put_json(s3, f"{output}/plan.json", summary)
    print("PIPELINE_PLAN", json.dumps(summary, sort_keys=True), flush=True)


def fetch(s3, root, row, path):
    name, size, etag, *_ = row
    ref = locator(f"{root}/{name}")
    if len(row) == 5:
        ref["VersionId"] = row[4]
    digest = sha256()
    ref["IfMatch"] = f'"{etag}"'
    try:
        response = s3.get_object(**ref)
    except ClientError as error:
        if error.response["Error"]["Code"] in {"NoSuchKey", "NoSuchVersion", "PreconditionFailed", "404"}:
            return "source_missing_or_changed", None
        raise
    with response["Body"] as incoming, path.open("wb") as output:
        for block in iter(lambda: incoming.read(BUFFER), b""):
            digest.update(block)
            output.write(block)
    if path.stat().st_size != size:
        raise ValueError("A source changed size after the snapshot")
    return "downloaded", digest.hexdigest()


def source_batches(rows):
    batch, bytes_ = [], 0
    for row in rows:
        if batch and (bytes_ + row[1] > SHARD_BYTES or len(batch) == FETCH_WORKERS):
            yield batch
            batch, bytes_ = [], 0
        batch.append(row)
        bytes_ += row[1]
    if batch:
        yield batch


def included_record(s3, source, prior, row, raw):
    name, size, etag, updated, *version = row
    result = {
        "source_path": safe_payload_name(name),
        "source_bytes": size,
        "source_etag": etag,
        "source_modified": updated,
        "source_version_id": version[0] if version else None,
    }
    if prohibited_path(name):
        return {**result, "disposition": "excluded_job_config_environment_or_credential_file", "source_etag": None}
    disposition, digest = fetch(s3, source, row, raw)
    if digest is None:
        return {**result, "disposition": disposition}
    result["source_sha256"] = digest
    if prior.get(name) == digest:
        return {**result, "disposition": "previously_archived", "archive_path": f"history/{result['source_path']}"}
    return {**result, "disposition": "downloaded"}


def pack_shard(s3, source, output, previous, shard, directory):
    stage, part = shard["stage"], shard["part"]
    base = f"intermediates/{stage}/part-{part:05d}"
    receipt_uri = f"{output}/receipts/{stage}/{part:05d}.json"
    rows = shard["objects"]
    input_digest = sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    try:
        old = read_json(s3, receipt_uri)
    except ClientError as error:
        if error.response["Error"]["Code"] not in {"NoSuchKey", "404"}:
            raise
    else:
        if old["source_snapshot_sha256"] == input_digest:
            return old
        raise ValueError("Existing shard receipt is bound to a different source snapshot")
    local = directory / "data.tar.zst"
    listings = directory / "objects.jsonl.zst"
    members = set()
    counts, modes, sizes = Counter(), Counter(), Counter()
    processed = 0
    with (
        local.open("wb") as compressed,
        zstandard.ZstdCompressor(level=5).stream_writer(compressed) as sink,
        tarfile.open(fileobj=sink, mode="w|") as archive,
        listings.open("wb") as index_stream,
        zstandard.ZstdCompressor(level=7).stream_writer(index_stream) as index_output,
        ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool,
    ):
        for group in source_batches(rows):
            raw_paths = [directory / f"raw-{i}" for i in range(len(group))]
            futures = [
                pool.submit(included_record, s3, source, previous, row, path)
                for row, path in zip(group, raw_paths, strict=True)
            ]
            for row, raw, future in zip(group, raw_paths, futures, strict=True):
                record = future.result()
                if record["disposition"] == "downloaded":
                    updated = directory / "updated"
                    try:
                        mode, extension = sanitize_payload(raw, updated, row[0])
                    except OmitPayload as error:
                        record["disposition"] = f"excluded_{error}"
                    except FORMAT_ERRORS:
                        record["disposition"] = "excluded_invalid_archive_or_table"
                    else:
                        digest = checksum(updated)
                        record.update(
                            disposition="archived",
                            transform=mode,
                            archive_sha256=digest,
                            archive_bytes=updated.stat().st_size,
                            archive_path=f"{base}.tar.zst",
                            member=f"blobs/{digest}{extension}",
                        )
                        if record["member"] not in members:
                            archive_member(archive, updated, record["member"])
                            members.add(record["member"])
                        modes[mode] += 1
                raw.unlink(missing_ok=True)
                counts[record["disposition"]] += 1
                sizes[record["disposition"]] += row[1]
                index_output.write((json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n").encode())
                processed += 1
                if processed % 500 == 0:
                    print("PIPELINE_PACK_PROGRESS", stage, part, processed, len(rows), flush=True)
    artifacts = {}
    for extension, path in ((".tar.zst", local), (".objects.jsonl.zst", listings)):
        remote = f"{output}/{base}{extension}"
        with path.open("rb") as data:
            s3.put_object(**locator(remote), Body=data)
        artifacts[base + extension] = {"bytes": path.stat().st_size, "sha256": checksum(path)}
    receipt = {
        "stage": stage,
        "part": part,
        "source_snapshot_sha256": input_digest,
        "counts": counts,
        "source_bytes": sizes,
        "transforms": modes,
        "artifacts": artifacts,
        "unique_sanitized_blobs": len(members),
    }
    put_json(s3, receipt_uri, receipt)
    return receipt


def pack(s3, output, index, lane=0, lanes=1):
    work = read_json(s3, f"{output}/plans/{index:03d}.json")
    with TemporaryDirectory(prefix="tf188-pipeline-archive-") as scratch:
        for shard in work["shards"][lane::lanes]:
            receipt = pack_shard(s3, work["source"], output, work["prior"], shard, Path(scratch))
            print("PIPELINE_PACKED", json.dumps(receipt, sort_keys=True), flush=True)


def task_index():
    return TaskAttempt.from_wire(os.environ["IRIS_TASK_ID"]).task_index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="action", required=True)
    planner = action.add_parser("plan")
    planner.add_argument("census")
    planner.add_argument("output")
    planner.add_argument("--workers", type=int, required=True)
    packer = action.add_parser("pack")
    packer.add_argument("output")
    packer.add_argument("--index", type=int)
    packer.add_argument("--indices", type=lambda value: tuple(int(item) for item in value.split(",")))
    packer.add_argument("--lane", type=int, default=0)
    packer.add_argument("--lanes", type=int, default=1)
    args = parser.parse_args()
    s3 = s3_client()
    if args.action == "plan":
        plan(s3, args.census, args.output, args.workers)
    else:
        index = args.index if args.index is not None else task_index()
        if not 0 <= args.lane < args.lanes:
            parser.error("--lane must be between zero and --lanes minus one")
        pack(s3, args.output, args.indices[index] if args.indices is not None else index, args.lane, args.lanes)


if __name__ == "__main__":
    main()
