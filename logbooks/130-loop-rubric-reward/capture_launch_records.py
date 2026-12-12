# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preserve exact workload argv and source bytes from a bounded Iris controller CSV."""

import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

JOB_PREFIX = "/benfeuer/loop-rubric-judge-"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    csv.field_size_limit(2_000_000)
    archive = args.output / "execution-archive"
    archive.mkdir(parents=True, exist_ok=True)
    records = []
    with args.metadata.open(newline="") as source:
        for row in csv.DictReader(source):
            assert row["job_id"].startswith(JOB_PREFIX)
            argv = json.loads(row["argv_json"])
            record = {
                "job": row["job_id"],
                "controller_cluster": "marin",
                "target_cluster": row["peer_id"],
                "state": int(row["state"]),
                "priority_band": int(row["priority_band"]),
                "cpu_millicores": int(row["res_cpu_millicores"]),
                "memory_bytes": int(row["res_memory_bytes"]),
                "disk_bytes": int(row["res_disk_bytes"]),
                "device": json.loads(row["res_device_json"]) if row["res_device_json"] else None,
                "timeout_ms": int(row["timeout_ms"]) if row["timeout_ms"] else None,
                "bundle_id": row["bundle_id"],
            }
            if argv[:2] == ["python", "-c"]:
                code = argv[2].encode()
                path = archive / (row["job_id"].rsplit("/", 1)[1] + ".py.b64")
                path.write_bytes(base64.encodebytes(code))
                record["inline_python_source"] = str(path.relative_to(args.output))
                record["inline_python_source_encoding"] = "base64"
                record["inline_python_sha256"] = hashlib.sha256(code).hexdigest()
                argv[2] = "<contents of inline_python_source>"
            record["entrypoint_argv"] = argv
            records.append(record)
    result = {
        "description": (
            "Exact historical workload argv/resources from bounded Iris controller metadata. "
            "Inline source bytes use base64 carriers to preserve hashes. Environment and secret fields were excluded. "
            "Includes failed attempts; see reproduction.md."
        ),
        "records": records,
    }
    (args.output / "launch-records.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
