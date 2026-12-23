# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read-only one-level listing of named in-region prefixes, for layout questions a probe cannot guess.

Each requested prefix reports its child names and, for each child directory, whether a ``train``
subdirectory holds parquet shards and how many. Nothing is read beyond one listing level per prefix,
and nothing is written outside the job's own report.
"""

from __future__ import annotations

import argparse
import json

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join


def _children(path: str) -> list[str]:
    if not StoragePath(path).exists():
        return []
    return sorted(str(entry).rstrip("/").rsplit("/", 1)[-1] for entry in StoragePath(path).ls())


def _describe(path: str) -> dict:
    children = _children(path)
    shards = 0
    for pattern in ("train/*.parquet", "*.parquet"):
        shards = sum(1 for _ in StoragePath(prefix_join(path, pattern)).glob())
        if shards:
            break
    return {"exists": StoragePath(path).exists(), "children": children, "own_parquet": shards}


def probe(paths: list[str]) -> dict:
    configure_coreweave_s3()
    return {path: _describe(path) for path in paths}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths", required=True, help="comma-separated prefixes")
    parser.add_argument("--expand", default="", help="comma-separated prefixes whose children are also described")
    args = parser.parse_args()
    paths = [path.strip() for path in args.paths.split(",") if path.strip()]
    report = probe(paths)
    for parent in [path.strip() for path in args.expand.split(",") if path.strip()]:
        for child in _children(parent):
            report[prefix_join(parent, child)] = _describe(prefix_join(parent, child))
    print(json.dumps(report, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
