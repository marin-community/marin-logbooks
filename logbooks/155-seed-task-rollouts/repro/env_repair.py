#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Measure and repair the pool rows whose setup files were too large to inline (marin-logbooks#155).

Every held row keeps an external setup reference because its build context did not fit
`inline_env_files.py`'s per-row budget. This script measures what each held task actually needs --
the per-task subset of its reference and the unique content behind that subset -- and then applies
the smallest faithful fix per source: an inline map for a small per-task subset, or a digest-pinned
image for a shared asset set. It writes a new filtered pool revision whose `POOL_TASK_KEY` values,
row order and shard identities are unchanged.

Runs as an in-region Iris CPU job on cw-rno2a. `--mode measure` writes the evidence only.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import logging
import os
import statistics
import tempfile
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi

from inline_env_files import classify, parse_reference

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("env_repair")

SLUG = "20261222"
PREFIX = f"s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-{SLUG}"
POOL = f"{PREFIX}/seed_tasks.filtered.v2.parquet"
UNRESOLVED = f"{PREFIX}/env_inline_unresolved.parquet"
MEASURE = f"{PREFIX}/env_repair/measure.json"
INSPECT = f"{PREFIX}/env_repair/inspect.json"

MODE_INSPECT = "inspect"
MODE_MEASURE = "measure"


def read_text(fs: Any, path: str) -> str:
    with fs.open(path, "rb") as handle:
        return handle.read().decode("utf-8")


def read_parquet(fs: Any, path: str) -> pa.Table:
    with fs.open(path, "rb") as handle:
        return pq.read_table(handle)


def put_json(fs: Any, payload: Any, remote: str, workdir: Path) -> None:
    local = workdir / remote.rsplit("/", 1)[-1]
    local.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    fs.put_file(str(local), remote)


def held_rows(fs: Any) -> tuple[pa.Table, set[str]]:
    """The pool rows the previous pass held, keyed by their content-derived identity."""
    pooled = read_parquet(fs, UNRESOLVED)
    keys = set(pooled.column("pool_task_key").to_pylist())
    table = read_parquet(fs, POOL)
    mask = [key in keys for key in table.column("POOL_TASK_KEY").to_pylist()]
    held = table.filter(pa.array(mask))
    if held.num_rows != len(keys):
        raise ValueError(f"The held set has {len(keys)} keys but {held.num_rows} pool rows")
    log.info("Held rows: %d", held.num_rows)
    return held, keys


def environment_shape(environment: str) -> dict[str, Any]:
    """The declared runtime knobs of one row's environment document, without the Dockerfile text."""
    text = (environment or "").strip()
    if not text:
        return {"kind": "empty"}
    if text.startswith("{"):
        document = json.loads(text)
        return {
            "kind": document.get("type", "json"),
            "image": document.get("image", ""),
            "cpus": document.get("cpus"),
            "memory_mb": document.get("memory_mb"),
            "storage_mb": document.get("storage_mb"),
            "notes": document.get("notes", ""),
            "dockerfile_sha256": hashlib.sha256((document.get("dockerfile") or "").encode()).hexdigest(),
            "dockerfile_head": "\n".join((document.get("dockerfile") or "").splitlines()[:6]),
            "dockerfile_lines": len((document.get("dockerfile") or "").splitlines()),
        }
    return {
        "kind": "dockerfile_text",
        "cpus": None,
        "memory_mb": None,
        "storage_mb": None,
        "dockerfile_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "dockerfile_head": "\n".join(text.splitlines()[:6]),
        "dockerfile_lines": len(text.splitlines()),
    }


def inspect(fs: Any, workdir: Path) -> dict[str, Any]:
    """What each held source's rows declare and the external reference each one keeps."""
    held, keys = held_rows(fs)
    columns = {name: held.column(name).to_pylist() for name in held.column_names}
    report: dict[str, Any] = {"pool": POOL, "rows": held.num_rows, "sources": {}}
    per_source: dict[str, list[int]] = collections.defaultdict(list)
    for index, source in enumerate(columns["SOURCE"]):
        per_source[source].append(index)
    for source, indices in sorted(per_source.items()):
        shapes = collections.Counter(
            json.dumps(environment_shape(columns["ENVIRONMENT"][index]), sort_keys=True) for index in indices
        )
        kinds = collections.Counter(classify(columns["ENVIRONMENT_FILES"][index]) for index in indices)
        workdirs = collections.Counter(columns["WORKDIR"][index] for index in indices)
        references = collections.Counter(columns["ENVIRONMENT_FILES"][index] for index in indices)
        report["sources"][source] = {
            "rows": len(indices),
            "environment_shapes": [json.loads(shape) for shape, _ in shapes.most_common(5)],
            "environment_shape_counts": [count for _, count in shapes.most_common(5)],
            "kinds": dict(kinds),
            "workdirs": {str(name): count for name, count in workdirs.most_common(10)},
            "distinct_references": len(references),
            "sample_references": [value[:300] for value, _ in references.most_common(3)],
            "sample_tasks": [columns["TASK_ID"][index] for index in indices[:3]],
        }
        log.info("INSPECT %-45s rows=%5d kinds=%s workdirs=%s", source, len(indices), dict(kinds), workdirs.most_common(3))
    put_json(fs, report, INSPECT, workdir)
    return report


def content_key(entry: Any) -> str:
    """A stable content identity: the LFS sha256 when the hub reports one, otherwise the git blob id."""
    lfs = getattr(entry, "lfs", None)
    sha = getattr(lfs, "sha256", None) if lfs is not None else None
    if sha:
        return "sha256:" + str(sha)
    blob = getattr(entry, "blob_id", None)
    if blob:
        return "blob:" + str(blob)
    raise ValueError(f"A tree entry carries no content identity: {entry}")


@dataclasses.dataclass
class Tree:
    repo: str
    revision: str
    entries: list[Any]
    by_path: dict[str, Any]

    def under(self, root: str) -> list[Any]:
        prefix = root.rstrip("/") + "/"
        return [entry for entry in self.entries if entry.path.startswith(prefix)]


def measurement_for_source(name: str, values: list[str], api: HfApi) -> dict[str, Any]:
    """Per-task subset sizes and unique-by-content cost for one source's held references."""
    kinds = collections.Counter(classify(value) for value in values)
    per_task: list[dict[str, Any]] = []
    unique: dict[str, int] = {}
    path_layout: collections.Counter = collections.Counter()
    trees: dict[tuple[str, str], Tree] = {}
    errors = collections.Counter()
    for value in values:
        reference = parse_reference(value)
        if reference.kind != "hf_dir":
            continue
        tree_key = (reference.repo, reference.revision)
        if tree_key not in trees:
            entries = list(
                api.list_repo_tree(reference.repo, revision=reference.revision, repo_type="dataset", recursive=True)
            )
            trees[tree_key] = Tree(
                repo=reference.repo,
                revision=reference.revision,
                entries=[entry for entry in entries if getattr(entry, "size", None) is not None],
                by_path={entry.path: entry for entry in entries if getattr(entry, "size", None) is not None},
            )
            log.info("Listed %s@%s: %d files", reference.repo, reference.revision[:12], len(trees[tree_key].entries))
        tree = trees[tree_key]
        root = reference.path
        selected = [
            entry
            for entry in tree.under(root)
            if not is_context_excluded(entry.path, root)
        ]
        if not selected:
            errors["no_files_under_reference"] += 1
            per_task.append({"files": 0, "bytes": 0, "max_bytes": 0, "path": reference.path})
            continue
        sizes = [int(entry.size) for entry in selected]
        for entry in selected:
            key = content_key(entry)
            unique[key] = max(unique.get(key, 0), int(entry.size))
        path_layout[tuple(sorted(entry.path[len(root.rstrip("/")) + 1 :].split("/")[0] for entry in selected))] += 1
        per_task.append(
            {
                "files": len(selected),
                "bytes": sum(sizes),
                "max_bytes": max(sizes),
                "path": reference.path,
                "largest": max(selected, key=lambda entry: entry.size).path,
            }
        )
    task_bytes = [item["bytes"] for item in per_task]
    max_files = [item["max_bytes"] for item in per_task]
    return {
        "rows_with_reference": len(per_task),
        "kinds": dict(kinds),
        "per_task_bytes": {
            "min": min(task_bytes) if task_bytes else 0,
            "median": int(statistics.median(task_bytes)) if task_bytes else 0,
            "max": max(task_bytes) if task_bytes else 0,
            "total_rows_weighted": sum(task_bytes),
        },
        "per_task_files": {
            "min": min((item["files"] for item in per_task), default=0),
            "median": int(statistics.median([item["files"] for item in per_task])) if per_task else 0,
            "max": max((item["files"] for item in per_task), default=0),
        },
        "largest_file_bytes": max(max_files) if max_files else 0,
        "unique_content": {"files": len(unique), "bytes": sum(unique.values())},
        "repos": {f"{repo}@{revision[:12]}": len(tree.entries) for (repo, revision), tree in trees.items()},
        "path_layouts": [
            {"top_level": list(layout), "rows": count} for layout, count in path_layout.most_common(6)
        ],
        "errors": dict(errors),
        "largest_tasks": sorted(per_task, key=lambda item: item["bytes"], reverse=True)[:5],
    }


def is_context_excluded(path: str, root: str) -> bool:
    """Mirror the inline pass: ignore tool directories and the Dockerfile itself."""
    relative = path[len(root.rstrip('/')) + 1 :] if root else path
    parts = relative.split("/")
    if any(part.lower() in ("solution", "tests", "verifier") for part in parts[:-1]):
        return True
    name = parts[-1].lower()
    if name == "dockerfile":
        return True
    return len(parts) == 1 and name in ("instruction.md", "task.yaml", "task.yml", "task.toml")


def measure(fs: Any, workdir: Path) -> dict[str, Any]:
    """Measure every held source's real per-task cost and the unique content behind it."""
    api = HfApi(token=token())
    held, _ = held_rows(fs)
    columns = {name: held.column(name).to_pylist() for name in ("SOURCE", "ENVIRONMENT_FILES")}
    per_source: dict[str, list[str]] = collections.defaultdict(list)
    for source, value in zip(columns["SOURCE"], columns["ENVIRONMENT_FILES"], strict=True):
        per_source[source].append(value)
    report: dict[str, Any] = {"pool": POOL, "sources": {}}
    for source, values in sorted(per_source.items()):
        report["sources"][source] = measurement_for_source(source, values, api)
        log.info("MEASURE %-45s %s", source, json.dumps(report["sources"][source]["per_task_bytes"]))
    put_json(fs, report, MEASURE, workdir)
    return report


def token() -> str | None:
    secret = Path("/run/rigging/secrets/HF_TOKEN")
    return secret.read_text(encoding="utf-8").strip() if secret.is_file() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=(MODE_INSPECT, MODE_MEASURE), required=True)
    parser.add_argument("--revision", default="")
    args = parser.parse_args()
    log.info("env_repair %s revision=%s", args.mode, args.revision)
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    for name in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(name).setLevel(logging.WARNING)
    fs, _ = fsspec.core.url_to_fs(PREFIX)
    with tempfile.TemporaryDirectory(prefix="env_repair_") as workdir_text:
        workdir = Path(workdir_text)
        if args.mode == MODE_INSPECT:
            inspect(fs, workdir)
            return
        measure(fs, workdir)


if __name__ == "__main__":
    main()
