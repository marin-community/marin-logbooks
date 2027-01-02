# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage reviewer records and typed Iris metrics alongside the pipeline archive."""

import argparse
import json
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import zstandard
from botocore.exceptions import ClientError
from p1_pipeline_archive import locator, put_json, read_json
from p1_pipeline_archive_census import s3_client
from p1_pipeline_archive_scrub import OmitPayload, archive_member, sanitize_payload
from p1_seal_hf_archive import checksum


def supplemental_file(s3, target, name, path, source, **details):
    with path.open("rb") as stream:
        s3.put_object(**locator(f"{target}/{name}"), Body=stream)
    return {"bytes": path.stat().st_size, "sha256": checksum(path), "source": source, **details}


def archive_documents(s3, target, inputs, local):
    archive = local / "review-records.tar.zst"
    evidence = []
    with (
        archive.open("wb") as output,
        zstandard.ZstdCompressor(level=6).stream_writer(output) as compressed,
        tarfile.open(fileobj=compressed, mode="w|") as tar,
    ):
        for source in sorted(inputs.rglob("*")):
            if not source.is_file() or source.is_symlink():
                continue
            relative = source.relative_to(inputs).as_posix()
            result = local / "sanitized"
            try:
                transform, extension = sanitize_payload(source, result, relative)
            except OmitPayload as error:
                evidence.append({"source_path": relative, "excluded": str(error)})
            else:
                archive_member(tar, result, relative + extension)
                evidence.append(
                    {
                        "source_path": relative,
                        "member": relative + extension,
                        "source_sha256": checksum(source),
                        "archive_sha256": checksum(result),
                        "source_bytes": source.stat().st_size,
                        "transform": transform,
                    }
                )
        index = local / "review-index.json"
        index.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        archive_member(tar, index, "index.json")
    name = "intermediates/supplementary/review-records.tar.zst"
    return {
        name: supplemental_file(
            s3,
            target,
            name,
            archive,
            "Design and review-loop records and archive implementation",
            items=sum("member" in row for row in evidence),
            excluded=sum("excluded" in row for row in evidence),
            source_bytes=sum(row.get("source_bytes", 0) for row in evidence),
        )
    }


def stage_projected_metrics(s3, target, projected, local):
    coverage = json.loads((projected / "coverage.json").read_text())
    result = {}
    for name, scope in sorted(coverage.items()):
        source = projected / f"{name}.jsonl.gz"
        safe = local / source.name
        sanitize_payload(source, safe, source.name)
        archive_name = f"intermediates/supplementary/{source.name}"
        result[archive_name] = supplemental_file(
            s3,
            target,
            archive_name,
            safe,
            "Finelog marin-cw server-side typed projection",
            items=scope["rows"],
            unavailable_slices=scope["unavailable_slices"],
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("documents", type=Path)
    parser.add_argument("--projected-metrics", type=Path)
    args = parser.parse_args()
    s3 = s3_client()
    with TemporaryDirectory(prefix="tf188-archive-supplementary-") as directory:
        local = Path(directory)
        try:
            result = read_json(s3, f"{args.output}/supplementary.json")
        except ClientError as error:
            if error.response["Error"]["Code"] not in {"NoSuchKey", "404"}:
                raise
            result = {}
        result.update(archive_documents(s3, args.output, args.documents, local))
        if args.projected_metrics:
            result.update(stage_projected_metrics(s3, args.output, args.projected_metrics, local))
        put_json(s3, f"{args.output}/supplementary.json", result)
    print("PIPELINE_SUPPLEMENTARY", json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
