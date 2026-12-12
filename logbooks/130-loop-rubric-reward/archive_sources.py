# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover task source files from immutable Iris bundles inside the bundle storage region."""

import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

SOURCE_PREFIX = "experiments/post_training/loop_rubric_judge/"
MAX_BUNDLE_BYTES = 50_000_000
CHUNK_BYTES = 4500


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--bundle-prefix", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    records = json.loads(args.records.read_text())["records"]
    bundles: dict[str, set[str]] = {}
    required_sources: dict[str, set[str]] = {}
    for record in records:
        argv = record["entrypoint_argv"]
        requested = bundles.setdefault(record["bundle_id"], set())
        if len(argv) > 1 and argv[0] == "python" and argv[1].endswith(".py"):
            requested.add(argv[1])
            if record["state"] not in (5, 6):
                required_sources.setdefault(record["bundle_id"], set()).add(argv[1])
    source_fs, source_key = filesystem_for(args.bundle_prefix)
    output_fs, output_key = filesystem_for(args.output)
    sources: dict[str, bytes] = {}
    inventory = []
    for bundle_id, requested in sorted(bundles.items()):
        key = source_key + "/" + bundle_id
        assert source_fs.info(key)["size"] <= MAX_BUNDLE_BYTES
        data = source_fs.cat(key)
        assert hashlib.sha256(data).hexdigest() == bundle_id
        files = []
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            names = set(bundle.namelist())
            required = required_sources.get(bundle_id, set())
            assert required <= names, (bundle_id, sorted(required - names))
            missing = sorted(requested - names)
            paths = sorted(
                (requested & names) | {name for name in names if name.startswith(SOURCE_PREFIX) and name.endswith(".py")}
            )
            for name in paths:
                content = bundle.read(name)
                content.decode("utf-8")
                digest = hashlib.sha256(content).hexdigest()
                sources[digest] = content
                files.append({"path": name, "sha256": digest, "bytes": len(content)})
        inventory.append({"bundle_id": bundle_id, "files": files, "missing_requested_sources_in_failed_jobs": missing})
    for digest, content in sorted(sources.items()):
        output_fs.pipe(output_key + "/sources/" + digest + ".py.txt", content)
        chunks = [content[offset : offset + CHUNK_BYTES] for offset in range(0, len(content), CHUNK_BYTES)] or [b""]
        for number, chunk in enumerate(chunks):
            print(
                json.dumps(
                    {
                        "kind": "source",
                        "sha256": digest,
                        "chunk": number,
                        "chunks": len(chunks),
                        "base64": base64.b64encode(chunk).decode(),
                    }
                ),
                flush=True,
            )
    result = {
        "validation": "passed",
        "bundle_prefix": args.bundle_prefix,
        "bundles": inventory,
        "unique_sources": len(sources),
    }
    output_fs.pipe(output_key + "/SOURCES.json", json.dumps(result, indent=2).encode())
    serialized = json.dumps(result).encode()
    chunks = [serialized[offset : offset + CHUNK_BYTES] for offset in range(0, len(serialized), CHUNK_BYTES)]
    for number, chunk in enumerate(chunks):
        print(
            json.dumps(
                {"kind": "inventory", "chunk": number, "chunks": len(chunks), "base64": base64.b64encode(chunk).decode()}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
