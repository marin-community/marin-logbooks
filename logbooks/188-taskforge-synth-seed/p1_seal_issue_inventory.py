# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inventory issue-linked P1 artifacts without following external source datasets."""

import argparse
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from p1_decon import write
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import file_sha256

DATA_SUFFIXES = (".parquet", ".arrow", ".jsonl", ".csv", ".tsv")


def links(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from links(child)
    elif isinstance(value, list):
        for child in value:
            yield from links(child)


def artifact(root: StoragePath, locator: str) -> StoragePath:
    path = root / locator
    if not path.is_relative_to(root) or ".." in path.segments:
        raise ValueError("Issue artifacts must stay under the #188 storage root")
    return path


def inventory(root: StoragePath, references: dict) -> dict:
    sources = {name: {"issue_link": True} for name in references["objects"]}
    for name in references["objects"]:
        path = artifact(root, name)
        if not any(token in path.name for token in ("receipt", "assets", "metrics")) or not path.exists():
            continue
        for target in links(json.loads(path.read_text())):
            if not target.startswith(f"{root}/") or not target.endswith(DATA_SUFFIXES):
                continue
            member = StoragePath(target).relative_to(root)
            sources.setdefault(member, {"parent_artifact": name})

    def inspect(item):
        name, evidence = item
        path = artifact(root, name)
        if not path.exists():
            return {"path": name, **evidence, "status": "missing"}
        return {"path": name, **evidence, "status": "verified", "bytes": path.size(), "sha256": file_sha256(path)}

    with ThreadPoolExecutor(max_workers=8) as pool:
        objects = list(pool.map(inspect, sorted(sources.items())))
    return {"issue": references["issue"], "objects": objects, "job_references": references["jobs"],
            "code_links": references["code_links"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=StoragePath)
    parser.add_argument("references", type=Path)
    parser.add_argument("output", type=StoragePath)
    args = parser.parse_args()
    result = inventory(args.root, json.loads(args.references.read_text()))
    write(args.output, result)
    missing = [item["path"] for item in result["objects"] if item["status"] == "missing"]
    print("P1_SEAL_ISSUE_INVENTORY", json.dumps({
        "objects": len(result["objects"]), "verified": len(result["objects"]) - len(missing),
        "bytes": sum(item.get("bytes", 0) for item in result["objects"]), "missing": missing,
    }, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
