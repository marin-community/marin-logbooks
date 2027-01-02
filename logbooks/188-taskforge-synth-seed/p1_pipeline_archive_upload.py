# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify and commit scrubbed pipeline shards to the private Taskforge dataset."""

import argparse
import io
import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from botocore.exceptions import ClientError
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from p1_pipeline_archive import STAGES, locator, put_json, read_json
from p1_pipeline_archive_census import s3_client
from p1_seal_hf_archive import BUFFER, checksum
from rigging.secrets import require_secret

MEBIBYTE = 1024**2
UPLOAD_BATCH_BYTES = 768 * MEBIBYTE
UPLOAD_BATCH_SHARDS = 24
OBJECT_INDEX_SCHEMA = pa.schema(
    [
        ("stage", pa.string()),
        ("source_path", pa.string()),
        ("source_bytes", pa.int64()),
        ("source_etag", pa.string()),
        ("source_modified", pa.string()),
        ("source_version_id", pa.string()),
        ("source_sha256", pa.string()),
        ("disposition", pa.string()),
        ("transform", pa.string()),
        ("archive_path", pa.string()),
        ("member", pa.string()),
        ("archive_bytes", pa.int64()),
        ("archive_sha256", pa.string()),
    ]
)


def shard_refs(plan):
    return [(stage, shard) for stage, count in sorted(plan["shards"].items()) for shard in range(count)]


def optional(s3, uri):
    try:
        return read_json(s3, uri)
    except ClientError as error:
        if error.response["Error"]["Code"] not in {"404", "NoSuchKey"}:
            raise
        return None


def staged_receipts(s3, output):
    loc = locator(f"{output}/receipts/")
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=loc["Bucket"], Prefix=loc["Key"]):
        for item in page.get("Contents", ()):
            name = item["Key"].removeprefix(loc["Key"])
            stage, member = name.split("/", 1)
            yield stage, int(member.removesuffix(".json"))


def stage_verified(s3, output, path, entry, local):
    local.parent.mkdir(parents=True, exist_ok=True)
    with s3.get_object(**locator(f"{output}/{path}"))["Body"] as stream, local.open("wb") as sink:
        shutil.copyfileobj(stream, sink, BUFFER)
    if local.stat().st_size != entry["bytes"] or checksum(local) != entry["sha256"]:
        raise ValueError("A regional archive shard failed its staging checksum")


def checked_commit(repo, api, token, files, scratch, message):
    previous = api.repo_info(repo, repo_type="dataset")
    if not previous.private:
        raise ValueError("The pipeline archive repository must be private")
    commit = api.create_commit(
        repo,
        repo_type="dataset",
        commit_message=message,
        parent_commit=previous.sha,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=local) for name, local in files.items()],
    )

    def verify(entry):
        name, local = entry
        downloaded = hf_hub_download(
            repo,
            name,
            repo_type="dataset",
            revision=commit.oid,
            token=token,
            cache_dir=scratch / "readback",
            force_download=True,
        )
        if checksum(Path(downloaded)) != checksum(local):
            raise ValueError("A Hub archive shard failed byte-for-byte readback")

    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(verify, files.items()))
    if not api.repo_info(repo, repo_type="dataset", revision=commit.oid).private:
        raise ValueError("The committed archive revision is not private")
    return commit.oid


def collect_batch(pending, ready, s3, output):
    receipts, nbytes = [], 0
    for stage, part in sorted(pending & ready):
        receipt = read_json(s3, f"{output}/receipts/{stage}/{part:05d}.json")
        size = sum(artifact["bytes"] for artifact in receipt["artifacts"].values())
        if receipts and (nbytes + size > UPLOAD_BATCH_BYTES or len(receipts) >= UPLOAD_BATCH_SHARDS):
            break
        receipts.append(receipt)
        nbytes += size
    return receipts


def submit_batch(repo, api, token, s3, output, receipts):
    with TemporaryDirectory(prefix="tf188-hf-shards-") as directory:
        scratch = Path(directory)
        artifacts = {path: entry for receipt in receipts for path, entry in receipt["artifacts"].items()}
        files = {path: scratch / path for path in artifacts}
        with ThreadPoolExecutor(max_workers=6) as workers:
            jobs = [
                workers.submit(stage_verified, s3, output, path, entry, files[path]) for path, entry in artifacts.items()
            ]
            for job in jobs:
                job.result()
        commit = checked_commit(
            repo, api, token, files, scratch, f"Archive {len(receipts)} scrubbed Taskforge pipeline shards"
        )
    for receipt in receipts:
        put_json(
            s3,
            f"{output}/uploaded/{receipt['stage']}/{receipt['part']:05d}.json",
            {
                "commit": commit,
                "artifacts": receipt["artifacts"],
                "source_snapshot_sha256": receipt["source_snapshot_sha256"],
            },
        )
    return commit


def read_index(s3, output, path):
    with (
        s3.get_object(**locator(f"{output}/{path}"))["Body"] as body,
        zstandard.ZstdDecompressor().stream_reader(body) as decompressed,
        io.TextIOWrapper(decompressed, encoding="utf-8") as lines,
    ):
        for line in lines:
            yield json.loads(line)


def build_catalog(s3, output, plan, scratch):
    reports = {}
    index_file = scratch / "objects.parquet"
    with pq.ParquetWriter(index_file, OBJECT_INDEX_SCHEMA, compression="zstd") as writer:
        for stage, part in shard_refs(plan):
            receipt = read_json(s3, f"{output}/receipts/{stage}/{part:05d}.json")
            uploaded = read_json(s3, f"{output}/uploaded/{stage}/{part:05d}.json")
            if any(receipt[field] != uploaded[field] for field in ("source_snapshot_sha256", "artifacts")):
                raise ValueError("An archive shard and its Hub verification receipt disagree")
            row = reports.setdefault(
                stage,
                {
                    "source_uri": plan["source"],
                    "counts": Counter(),
                    "source_bytes": Counter(),
                    "shards": {},
                    "transforms": Counter(),
                    "unique_sanitized_blobs": 0,
                },
            )
            row["counts"].update(receipt["counts"])
            row["source_bytes"].update(receipt["source_bytes"])
            row["transforms"].update(receipt["transforms"])
            row["shards"].update(receipt["artifacts"])
            row["unique_sanitized_blobs"] += receipt["unique_sanitized_blobs"]
            path = next(path for path in receipt["artifacts"] if path.endswith("objects.jsonl.zst"))
            records = [{"stage": stage, **record} for record in read_index(s3, output, path)]
            if len(records) != sum(receipt["counts"].values()):
                raise ValueError("An object index disagrees with its packing receipt")
            writer.write_table(pa.Table.from_pylist(records, OBJECT_INDEX_SCHEMA))
    for stage, row in reports.items():
        row["object_count"] = sum(row["counts"].values())
        row["listed_source_bytes"] = sum(row["source_bytes"].values())
        baseline = plan["stages"][stage]
        if baseline["objects"] != row["object_count"] or baseline["source_bytes"] != row["listed_source_bytes"]:
            raise ValueError("A published stage disagrees with its source census")
        row["published_files"] = len(row["shards"])
        row["published_bytes"] = sum(artifact["bytes"] for artifact in row["shards"].values())
        inventory = json.dumps(row["shards"], sort_keys=True, separators=(",", ":")).encode()
        row["sha256"] = sha256(inventory).hexdigest()
    if len(reports) != len(plan["stages"]):
        raise ValueError("The Hub staging catalog is missing a pipeline stage")
    if pq.ParquetFile(index_file).metadata.num_rows != sum(row["object_count"] for row in reports.values()):
        raise ValueError("The Parquet object index lost source rows")
    return reports, index_file


def stage_card(plan, reports, index_sha, supplemental):
    src = f"https://filer.marina.oa.dev/#{quote(plan['source'], safe='')}"
    lines = [
        "## Full pipeline inventory",
        "",
        "The Parquet object index records each retained source object or version, the disposition, "
        "the original and archived checksums where available, and the tar shard and member to extract. "
        "Some log objects have only their typed metrics. A source object can map to the same sanitized "
        "blob as another object in its shard.",
        "",
        "[Object index](intermediates/objects.parquet) · "
        "[Checksums and per-stage dispositions](intermediates/inventory.json)",
        "",
        "| Stage | Source objects | Archived objects | Source bytes | Hub files "
        "| Hub bytes | Stage SHA-256 | Source URI |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for stage, row in sorted(reports.items()):
        lines.append(
            f"| {STAGES[stage]} | {row['object_count']:,} | {row['counts']['archived']:,} "
            f"| {row['listed_source_bytes']:,} | {row['published_files']:,} | {row['published_bytes']:,} "
            f"| \x60{row['sha256']}\x60 | [Regional prefix]({src}) |"
        )
    lines.extend(
        [
            "",
            "The stage SHA-256 hashes the canonical JSON map of shard paths, byte sizes and SHA-256s. "
            f"The object-index SHA-256 is \x60{index_sha}\x60.",
            "",
            f"The source versioning mode was {plan['version_mode']}. "
            f"The inventory includes {plan['older_object_versions']:,} accessible noncurrent versions. "
            "It can describe only artifacts that were retained by the original runs or object store. "
            "It records exclusions for credential files, job configuration, unsupported bytes and unavailable objects.",
            "",
        ]
    )
    if supplemental:
        lines.extend(
            [
                "### Supplementary records",
                "",
                "| Dataset file | Source | Records | Bytes | SHA-256 |",
                "| --- | --- | ---: | ---: | --- |",
            ]
        )
        for name, artifact in sorted(supplemental.items()):
            lines.append(
                f"| [{name}]({name}) | {artifact['source']} | {artifact['items']:,} "
                f"| {artifact['bytes']:,} | \x60{artifact['sha256']}\x60 |"
            )
        lines.append("")
    return "\n".join(lines)


def finalize(repo, api, token, s3, output, plan):
    with TemporaryDirectory(prefix="tf188-hf-catalog-") as directory:
        scratch = Path(directory)
        reports, index = build_catalog(s3, output, plan, scratch)
        index_sha = checksum(index)
        supplementary = read_json(s3, f"{output}/supplementary.json")
        if "intermediates/supplementary/review-records.tar.zst" not in supplementary:
            raise ValueError("The supplementary reviewer and source records have not been staged")
        files = {}
        for name, entry in supplementary.items():
            local = scratch / name
            stage_verified(s3, output, name, entry, local)
            files[name] = local
        commit = api.repo_info(repo, repo_type="dataset").sha
        current_readme = hf_hub_download(
            repo, "README.md", repo_type="dataset", token=token, revision=commit, cache_dir=scratch / "previous"
        )
        readme = scratch / "README.md"
        previous = Path(current_readme).read_text().split("\n## Full pipeline inventory\n", 1)[0]
        readme.write_text(previous.rstrip() + "\n\n" + stage_card(plan, reports, index_sha, supplementary))
        inventory = scratch / "inventory.json"
        result = {
            "description": "Retained full #188 pipeline inventory and exclusion dispositions",
            "source_snapshot": {
                key: plan[key]
                for key in (
                    "source",
                    "version_mode",
                    "older_object_versions",
                    "delete_markers",
                    "prior_issue_objects",
                )
            },
            "stages": reports,
            "object_index_sha256": index_sha,
            "supplementary": supplementary,
        }
        inventory.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        files.update(
            {"README.md": readme, "intermediates/inventory.json": inventory, "intermediates/objects.parquet": index}
        )
        final = checked_commit(repo, api, token, files, scratch, "Publish verified Taskforge pipeline inventory")
    summary = {
        "repo": repo,
        "commit": final,
        "object_index_sha256": index_sha,
        "supplementary": supplementary,
        "stages": {stage: {k: v for k, v in row.items() if k != "shards"} for stage, row in reports.items()},
    }
    put_json(s3, f"{output}/hf-final-receipt.json", summary)
    print("PIPELINE_HF_VERIFIED", json.dumps(summary, sort_keys=True), flush=True)


def upload(repo, output):
    s3 = s3_client()
    plan = read_json(s3, f"{output}/plan.json")
    token = require_secret("HF_RESTRICTED_WRITE_TOKEN")
    api = HfApi(token=token)
    pending = set(shard_refs(plan))
    for stage, part in sorted(pending.copy()):
        if optional(s3, f"{output}/uploaded/{stage}/{part:05d}.json"):
            pending.remove((stage, part))
    while pending:
        ready = set(staged_receipts(s3, output))
        batch = collect_batch(pending, ready, s3, output)
        if not batch:
            time.sleep(20)
            continue
        commit = submit_batch(repo, api, token, s3, output, batch)
        for receipt in batch:
            pending.remove((receipt["stage"], receipt["part"]))
        print(
            "PIPELINE_HF_BATCH",
            json.dumps(
                {
                    "commit": commit,
                    "shards": len(batch),
                    "shards_remaining": len(pending),
                }
            ),
            flush=True,
        )
    finalize(repo, api, token, s3, output, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo")
    parser.add_argument("output")
    args = parser.parse_args()
    try:
        upload(args.repo, args.output)
    except HfHubHTTPError as error:
        raise SystemExit(f"PIPELINE_HF_HTTP {error.response.status_code}") from None


if __name__ == "__main__":
    main()
