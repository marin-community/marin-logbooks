# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Census the retained #188 object prefixes with regional S3 credentials."""

import argparse
import json
from collections import Counter
from pathlib import PurePosixPath
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError


def s3_client():
    return boto3.client(
        "s3",
        config=Config(
            s3={"addressing_style": "virtual"},
            max_pool_connections=20,
            retries={"mode": "adaptive", "total_max_attempts": 12},
        ),
    )


def census(s3, root, output):
    source = urlsplit(root)
    dest = urlsplit(output)
    prefix = source.path.strip("/") + "/"
    output_prefix = dest.path.strip("/").rsplit("/", 1)[0] + "/"
    objects = []
    stats = {}
    suffixes = Counter()
    basenames = Counter()
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=source.netloc, Prefix=prefix):
        for obj in page.get("Contents", ()):
            key = obj["Key"]
            relative = key.removeprefix(prefix)
            if key.startswith(output_prefix) or key.endswith("/"):
                continue
            objects.append([relative, obj["Size"], obj["ETag"].strip('"'), obj["LastModified"].isoformat()])
            parts = relative.split("/")
            group = "/".join(parts[: 3 if parts[0] == "p1" and len(parts) > 3 else 1])
            count = stats.setdefault(group, [0, 0])
            count[0] += 1
            count[1] += obj["Size"]
            path = PurePosixPath(relative)
            suffixes["".join(path.suffixes[-2:]) if path.suffix in (".gz", ".zst") else path.suffix] += 1
            basenames[path.name] += 1
    try:
        versions_page = s3.list_object_versions(Bucket=source.netloc, Prefix=prefix, MaxKeys=5)
        version_state = {
            "present": any(r["VersionId"] != "null" for r in versions_page.get("Versions", ())),
            "sampled": len(versions_page.get("Versions", ())),
            "truncated": versions_page["IsTruncated"],
        }
    except ClientError as error:
        version_state = {"api_status": error.response["Error"]["Code"]}
    payload = {"source": root, "objects": sorted(objects), "version_probe": version_state}
    s3.put_object(
        Bucket=dest.netloc,
        Key=dest.path.strip("/"),
        Body=json.dumps(payload, separators=(",", ":")).encode(),
        ContentType="application/json",
    )
    top = sorted(stats.items(), key=lambda item: -item[1][1])
    print(
        "PIPELINE_CENSUS",
        json.dumps(
            {
                "object_count": len(objects),
                "source_bytes": sum(o[1] for o in objects),
                "groups": top[:60],
                "group_count": len(top),
                "suffixes": suffixes.most_common(35),
                "common_names": basenames.most_common(40),
                "version_probe": version_state,
            },
            sort_keys=True,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("output")
    args = parser.parse_args()
    census(s3_client(), args.root, args.output)


if __name__ == "__main__":
    main()
