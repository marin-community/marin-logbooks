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
import base64
import collections
import concurrent.futures
import dataclasses
import gzip
import hashlib
import io
import json
import logging
import os
import re
import shlex
import shutil
import statistics
import subprocess
import threading
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from inline_env_files import classify, parse_reference
from rigging.filesystem.buckets import filesystem_for

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("env_repair")

SLUG = "20261222"
PREFIX = f"s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-{SLUG}"
POOL = f"{PREFIX}/seed_tasks.filtered.v2.parquet"
UNRESOLVED = f"{PREFIX}/env_inline_unresolved.parquet"
MEASURE = f"{PREFIX}/env_repair/measure.json"
INSPECT = f"{PREFIX}/env_repair/inspect.json"
PLAN = f"{PREFIX}/env_repair/plan.json"
POOL_V3 = f"{PREFIX}/seed_tasks.filtered.v3.parquet"
POOL_V4 = f"{PREFIX}/seed_tasks.filtered.v4.parquet"
REPORT = f"{PREFIX}/env_repair_report.json"
SHARDS = f"{PREFIX}/shards.parquet"
ASSIGNMENTS = f"{PREFIX}/assignments.parquet"
MANIFEST = f"{PREFIX}/shard_manifest.json"
AUDIT = f"{PREFIX}/pool_audit.json"
README = f"{PREFIX}/README.md"
BACKUP = f"{PREFIX}/env_repair/backup"

MODE_INSPECT = "inspect"
MODE_MEASURE = "measure"
MODE_PROBE = "probe"
MODE_BUILD = "build"
MODE_APPLY = "apply"
MODE_VERIFY = "verify"
MODE_PATHS = "paths"
MODE_STAGE = "stage"
MODE_PUSH = "push"
MODE_APPLY_INLINE = "apply-inline"
MODE_VERIFY_INLINE = "verify-inline"

SOURCE_SQLITE = "birdsql/six-gym-sqlite"
SOURCE_PG = "birdsql/six-gym-pg-1.5"
SOURCE_PROGRAMGYM = "ProgramGym/programgym-1648"
SOURCE_DATAWORLD = "Zhanli-Li/DataWorld-Train-2k-part1"
SOURCE_WEBUNIVERSE = "WebUniverse-NSL/WebUniverse-Env (fuzzed)"
SOURCE_AUTOMATION = "harness-hub/automation-adapter-envs"
SOURCE_OFFICERL = "baidu-frontier-research/OfficeRL-500"

# The largest setup collection one digest-pinned image holds when a source's tasks do not share
# their files. A sandbox starts from its own image, so the bound keeps the image well under the
# 10 GB Daytona disk cap even after the base layers.
ASSET_GROUP_BYTES = 1_500_000_000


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


def _secret(name: str) -> str | None:
    secret = Path(f"/run/rigging/secrets/{name}")
    return secret.read_text(encoding="utf-8").strip() if secret.is_file() else None


def token() -> str | None:
    return _secret("HF_TOKEN") or _secret("HF_RESTRICTED_WRITE_TOKEN")


def push_token() -> str | None:
    return _secret("HF_RESTRICTED_WRITE_TOKEN") or _secret("HF_TOKEN")


def docker_instructions(text: str) -> list[str]:
    """Split a Dockerfile into logical instructions, joining backslash continuations."""
    instructions: list[str] = []
    buffer = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        buffer += stripped
        if buffer.strip():
            instructions.append(buffer.strip())
        buffer = ""
    if buffer.strip():
        instructions.append(buffer.strip())
    return instructions


def copy_rules(dockerfile: str) -> list[tuple[str, str]]:
    """Every `COPY`/`ADD` source and destination, in order, as the recipe writes them."""
    rules: list[tuple[str, str]] = []
    for instruction in docker_instructions(dockerfile):
        head, _, rest = instruction.partition(" ")
        if head.upper() not in {"COPY", "ADD"} or rest.startswith("--from"):
            continue
        if rest.startswith("["):
            items = [str(item) for item in json.loads(rest)]
        else:
            items = [item for item in rest.split() if not item.startswith("--")]
        if len(items) >= 2:
            rules.extend((source, items[-1]) for source in items[:-1])
    return rules


def context_destination(relative: str, rules: list[tuple[str, str]]) -> str | None:
    """The in-image path a build-context file lands on under this recipe, or None when it is not copied."""
    for source, destination in rules:
        if source in {".", "./"}:
            return (destination.rstrip("/") + "/" + relative).lstrip("/")
        cleaned = source.lstrip("./")
        if cleaned.endswith("/"):
            base = cleaned.rstrip("/")
            if relative == base or relative.startswith(base + "/"):
                remainder = relative[len(base) :].lstrip("/")
                return (destination.rstrip("/") + "/" + remainder).lstrip("/")
        elif relative == cleaned:
            if destination.endswith("/"):
                return (destination + relative.rsplit("/", 1)[-1]).lstrip("/")
            return destination.lstrip("/")
    return None


def content_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def http_fetch(repo: str, revision: str, path: str, workdir: Path) -> Path:
    """Download one pinned repository file with an explicit connect/read timeout and one retry."""
    target = workdir / f"hf-{content_sha256(f'{repo}@{revision}/{path}'.encode())[:20]}"
    if target.is_file() and target.stat().st_size:
        return target
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{urllib.parse.quote(path)}"
    headers = {"User-Agent": "marin-env-repair/1.0"}
    auth = token()
    if auth:
        headers["Authorization"] = f"Bearer {auth}"
    for attempt in range(5):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as response, target.open("wb") as output:
                shutil.copyfileobj(response, output, 1 << 20)
            if target.stat().st_size:
                return target
        except urllib.error.HTTPError as error:
            if error.code in {429, 500, 502, 503, 504} and attempt < 4:
                retry_after = int(error.headers.get("Retry-After") or 0)
                time.sleep(min(retry_after or 2 ** (attempt + 1), 40))
                continue
            raise
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"empty download for {repo}@{revision}/{path}")


def probe_webuniverse(value: str) -> dict[str, Any]:
    """Resolve one fuzzed WebUniverse archive to the directory its task actually builds from."""
    reference = parse_reference(value)
    result: dict[str, Any] = {"archive": reference.archive, "declared": reference.subpath}
    path = http_fetch(reference.repo, reference.revision, reference.archive, Path(tempfile.gettempdir()))
    with tarfile.open(path, "r:*") as archive:
        members = [(member.name, member.size, member.mode) for member in archive.getmembers() if member.isfile()]
        names = [name for name, _, _ in members]
        declared = reference.subpath.rstrip("/") + "/"
        candidates = sorted(
            {name.rsplit("/environment/", 1)[0] + "/environment/" for name in names if "/environment/" in name}
        )
        parts = reference.subpath.rstrip("/").split("/")
        task_name = parts[-2] if len(parts) >= 2 else ""
        resolved = ""
        resolution = ""
        if any(name.startswith(declared) for name in names):
            resolved, resolution = declared, "declared"
        else:
            preferred = [candidate for candidate in candidates if candidate.rstrip("/").endswith("/" + task_name)]
            if len(preferred) == 1:
                resolved, resolution = preferred[0], "corrected"
            elif len(candidates) == 1:
                resolved, resolution = candidates[0], "corrected"
        result["candidates"] = candidates[:4]
        result["layout"] = names[:12]
        if not resolved:
            result["resolution"] = "no_environment_directory"
            return result
        files = [
            (name[len(resolved) :], size)
            for name, size, _ in members
            if name.startswith(resolved) and not is_context_excluded(name, resolved)
        ]
        dockerfile = ""
        for name, _, _ in members:
            if name == resolved + "Dockerfile":
                handle = archive.extractfile(name)
                dockerfile = handle.read().decode("utf-8", errors="replace") if handle else ""
                break
        rules = copy_rules(dockerfile)
        covered = sum(1 for relative, _ in files if context_destination(relative, rules) is not None)
        hashes = []
        for relative, size in files:
            handle = archive.extractfile(resolved + relative)
            payload = handle.read() if handle else b""
            hashes.append([content_sha256(payload), len(payload)])
        result.update(
            {
                "resolution": resolution,
                "root": resolved,
                "archive_local": path,
                "dockerfile": dockerfile,
                "bytes": sum(size for _, size in files),
                "files": len(files),
                "covered_by_copy": covered,
                "copy_rules": rules,
                "hashes": hashes,
            }
        )
    return result


def probe_webuniverse_source(values: list[str]) -> dict[str, Any]:
    """Every fuzzed task's archive: does the declared build directory exist, and what does it cost."""
    results: list[dict[str, Any]] = []
    resolutions: collections.Counter = collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(probe_webuniverse, value) for value in values]
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            try:
                results.append(future.result())
            except Exception as error:  # a gated or corrupt archive is evidence, not a crash
                results.append({"resolution": "fetch_failed", "error": repr(error)[:300], "archive": ""})
            if done % 500 == 0:
                log.info("probed %d/%d WebUniverse archives", done, len(values))
    for result in results:
        resolutions[result.get("resolution", "unknown")] += 1
    resolved = [result for result in results if result.get("root")]
    unique: dict[str, int] = {}
    for result in resolved:
        for digest, size in result.get("hashes", []):
            unique[digest] = max(unique.get(digest, 0), int(size))
    rules_sets = collections.Counter(json.dumps(result.get("copy_rules", [])) for result in resolved)
    return {
        "rows": len(values),
        "resolutions": dict(resolutions),
        "resolved_rows": len(resolved),
        "resolved_bytes_rows_weighted": sum(int(result.get("bytes", 0)) for result in resolved),
        "largest_task_bytes": max((int(result.get("bytes", 0)) for result in resolved), default=0),
        "unique_content_bytes": sum(unique.values()),
        "unique_content_files": len(unique),
        "files_covered_by_copy": sum(int(result.get("covered_by_copy", 0)) for result in resolved),
        "files_total": sum(int(result.get("files", 0)) for result in resolved),
        "copy_rule_sets": rules_sets.most_common(5),
        "unresolved_examples": [
            {"archive": result.get("archive"), "declared": result.get("declared"), "layout": result.get("layout", []),
             "candidates": result.get("candidates", []), "error": result.get("error", "")}
            for result in results
            if not result.get("root")
        ][:10],
        "tasks": [
            {
                "archive": result.get("archive", ""),
                "declared": result.get("declared", ""),
                "root": result.get("root", ""),
                "resolution": result.get("resolution", ""),
                "bytes": result.get("bytes", 0),
                "error": result.get("error", ""),
            }
            for result in results
        ],
    }


def probe_programgym(values: list[str], task_keys: list[str], task_ids: list[str], api: HfApi) -> dict[str, Any]:
    """Group each held ProgramGym task by the shared toolchain its recipe builds and by asset set."""
    repo, revision = "", ""
    tasks: list[dict[str, Any]] = []
    for value, key, task_id in zip(values, task_keys, task_ids, strict=True):
        reference = parse_reference(value)
        repo, revision = reference.repo, reference.revision
        task_dir = reference.path.rstrip("/")
        entries = {
            entry.path.rsplit("/", 1)[-1]: entry
            for entry in api.list_repo_tree(
                repo, path_in_repo=task_dir + "/environment", revision=revision, repo_type="dataset"
            )
            if getattr(entry, "size", None) is not None
        }
        if "Dockerfile" not in entries:
            tasks.append({"pool_task_key": key, "task_id": task_id, "task_dir": task_dir, "error": "no Dockerfile"})
            continue
        dockerfile = hf_hub_download(
            repo, f"{task_dir}/environment/Dockerfile", repo_type="dataset", revision=revision, token=token()
        )
        text = Path(dockerfile).read_text(encoding="utf-8")
        instructions = docker_instructions(text)
        split = 0
        for index, instruction in enumerate(instructions):
            head, _, rest = instruction.partition(" ")
            if head.upper() in {"ADD", "COPY"} and not rest.startswith("--from"):
                sources = rest.split()[:-1]
                if any(not source.endswith("programgym-go.tar.gz") for source in sources):
                    split = index
                    break
        prefix = "\n".join(instructions[:split])
        suffix = "\n".join(instructions[split:])
        files = {
            name: int(entry.size)
            for name, entry in entries.items()
            if name != "Dockerfile"
        }
        tasks.append(
            {
                "pool_task_key": key,
                "task_id": task_id,
                "task_dir": task_dir,
                "base": next(
                    (instruction.split(None, 1)[1].strip() for instruction in instructions if instruction.upper().startswith("FROM ")),
                    "",
                ),
                "prefix_sha256": content_sha256(prefix.encode()),
                "prefix": prefix,
                "suffix": suffix,
                "files": files,
                "bytes": sum(files.values()),
                "dockerfile": text,
            }
        )
        if len(tasks) % 250 == 0:
            log.info("planned %d/%d ProgramGym tasks", len(tasks), len(values))
    variants: dict[str, dict[str, Any]] = {}
    for task in tasks:
        if "prefix" not in task:
            continue
        variants.setdefault(task["prefix_sha256"], {"base": task["base"], "prefix": task["prefix"], "tasks": []})[
            "tasks"
        ].append(task["task_dir"])
    # Group the assets of one toolchain variant into bounded images so a sandbox pulls only its own set.
    groups: list[dict[str, Any]] = []
    for variant_sha, variant in sorted(variants.items()):
        members = sorted(
            (task for task in tasks if task.get("prefix_sha256") == variant_sha), key=lambda task: task["task_dir"]
        )
        current: list[dict[str, Any]] = []
        current_bytes = 0
        for task in members:
            if current and current_bytes + int(task["bytes"]) > ASSET_GROUP_BYTES:
                groups.append({"variant": variant_sha, "tasks": current})
                current, current_bytes = [], 0
            current.append(task)
            current_bytes += int(task["bytes"])
        if current:
            groups.append({"variant": variant_sha, "tasks": current})
    return {
        "repo": repo,
        "revision": revision,
        "rows": len(values),
        "variants": {
            sha: {"base": variant["base"], "tasks": len(variant["tasks"]), "prefix": variant["prefix"]}
            for sha, variant in variants.items()
        },
        "groups": [
            {
                "tag": f"programgym-g{index:03d}",
                "variant": group["variant"],
                "bytes": sum(int(task["bytes"]) for task in group["tasks"]),
                "tasks": [{"pool_task_key": task["pool_task_key"], "task_dir": task["task_dir"]} for task in group["tasks"]],
            }
            for index, group in enumerate(groups)
        ],
    }


def probe_hf_dir_source(source: str, values: list[str], api: HfApi) -> dict[str, Any]:
    """Per-task file lists and copy destinations for a source whose reference is an HF directory."""
    trees: dict[tuple[str, str], list[Any]] = {}
    tasks: list[dict[str, Any]] = []
    for value in values:
        reference = parse_reference(value)
        key = (reference.repo, reference.revision)
        if key not in trees:
            trees[key] = [
                entry
                for entry in api.list_repo_tree(reference.repo, revision=reference.revision, repo_type="dataset", recursive=True)
                if getattr(entry, "size", None) is not None
            ]
        root = reference.path.rstrip("/") + "/"
        entries = [
            (entry.path[len(root) :], int(entry.size))
            for entry in trees[key]
            if entry.path.startswith(root) and not is_context_excluded(entry.path, root)
        ]
        dockerfile_entry = next((entry.path for entry in trees[key] if entry.path == root + "Dockerfile"), None)
        dockerfile = ""
        if dockerfile_entry:
            path = hf_hub_download(reference.repo, dockerfile_entry, repo_type="dataset", revision=reference.revision, token=token())
            dockerfile = Path(path).read_text(encoding="utf-8")
        rules = copy_rules(dockerfile)
        destinations = {relative: context_destination(relative, rules) for relative, _ in entries}
        tasks.append(
            {
                "root": root,
                "bytes": sum(size for _, size in entries),
                "files": len(entries),
                "copy_rules": rules,
                "unmapped": [relative for relative, destination in destinations.items() if destination is None],
                "largest": max(entries, key=lambda item: item[1])[0] if entries else "",
            }
        )
    return {
        "rows": len(values),
        "tasks": tasks,
        "unmapped_rows": sum(1 for task in tasks if task["unmapped"]),
        "copy_rule_sets": collections.Counter(json.dumps(task["copy_rules"]) for task in tasks).most_common(5),
    }


def probe(fs: Any, workdir: Path, only: str) -> dict[str, Any]:
    """Plan the fix for every held source: what each task's assets are and how they will be delivered."""
    api = HfApi(token=token())
    held, _ = held_rows(fs)
    columns = {name: held.column(name).to_pylist() for name in ("SOURCE", "TASK_ID", "POOL_TASK_KEY", "ENVIRONMENT_FILES")}
    wanted = set(only.split(",")) if only else None
    per_source: dict[str, list[int]] = collections.defaultdict(list)
    for index, source in enumerate(columns["SOURCE"]):
        if wanted is None or source in wanted:
            per_source[source].append(index)
    report: dict[str, Any] = {"pool": POOL, "sources": {}}
    for source, indices in sorted(per_source.items()):
        values = [columns["ENVIRONMENT_FILES"][index] for index in indices]
        if source == SOURCE_WEBUNIVERSE:
            report["sources"][source] = probe_webuniverse_source(values)
        elif source == SOURCE_PROGRAMGYM:
            report["sources"][source] = probe_programgym(
                values,
                [columns["POOL_TASK_KEY"][index] for index in indices],
                [columns["TASK_ID"][index] for index in indices],
                api,
            )
        else:
            report["sources"][source] = probe_hf_dir_source(source, values, api)
        log.info("PROBE %-45s %s", source, json.dumps(_probe_summary(report["sources"][source]))[:500])
    report["tasks"] = {
        source: {columns["POOL_TASK_KEY"][index]: columns["TASK_ID"][index] for index in indices}
        for source, indices in per_source.items()
    }
    put_json(fs, report, PLAN, workdir)
    return report


def _probe_summary(value: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value[key]
        for key in ("rows", "resolutions", "resolved_rows", "unmapped_rows", "variants", "groups")
        if key in value
    }


IMAGE_REPO = "cr.hf.co/open-athena/seedtasks-envs"
DRY_RUN = False
# Image layers are staged in the region the building job runs in; the pool and its report stay in rno2a.
STAGE = "s3://marin-us-east-02a/marin/users/benfeuer/seedtasks/rollouts-20261222/env_repair/stage"
STAGED = f"{PREFIX}/env_repair/staged.json"
DIGESTS = f"{PREFIX}/env_repair/digests.json"
BUILD_ROOT = Path("/tmp/env_repair_build")
OCI_MANIFEST_TYPE = "application/vnd.oci.image.manifest.v1+json"
OCI_INDEX_TYPE = "application/vnd.oci.image.index.v1+json"
OCI_LAYER_TYPE = "application/vnd.oci.image.layer.v1.tar+gzip"
DEFAULT_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# The inlining pass's per-file and per-task budget: a context that fits is inlined into the row.
INLINE_FILE_BYTES = 64_000
INLINE_TASK_BYTES = 2_000_000
DISK_CAP_BYTES = 10 * 1024**3


def run_command(command: list[str], timeout: int = 3600, check: bool = True) -> subprocess.CompletedProcess:
    log.info("RUN %s", " ".join(command[:8]) + (" ..." if len(command) > 8 else ""))
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if check and result.returncode != 0:
        raise RuntimeError(f"{command[0]} failed rc={result.returncode}: {result.stderr[-1500:]}{result.stdout[-500:]}")
    return result


def run_network_command(
    command: list[str], attempts: int = 4, timeout: int = 3600, base_delay: float = 5
) -> None:
    """Run a registry call, retrying transient gateway, rate-limit and timeouts with growing waits."""
    last = None
    for attempt in range(attempts):
        result = run_command(command, timeout=timeout, check=False)
        if result.returncode == 0:
            return
        last = result
        if attempt < attempts - 1:
            delay = min(base_delay * (2**attempt), 180)
            log.warning("network command failed (attempt %d/%d, waiting %.0fs): %s", attempt + 1, attempts, delay, result.stderr[-300:])
            time.sleep(delay)
    raise RuntimeError(f"{command[0]} failed after {attempts} attempts: {last.stderr[-1200:] if last else ''}")


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60]


def canonical_json(payload: Any) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()


def write_blob(layout: Path, payload: bytes) -> tuple[str, int]:
    digest = "sha256:" + hashlib.sha256(payload).hexdigest()
    path = layout / "blobs" / "sha256" / digest.split(":", 1)[1]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return digest, len(payload)


class OciImage:
    """A registry image unpacked into an OCI layout on local disk."""

    def __init__(self, root: Path, reference: str, authfile: Path) -> None:
        self.reference = reference
        self.directory = root / slug(reference)
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        if not (self.directory / "oci-layout").is_file():
            run_network_command(
                [
                    "skopeo",
                    "--insecure-policy",
                    "copy",
                    "--override-os",
                    "linux",
                    "--override-arch",
                    "amd64",
                    "--src-authfile",
                    str(authfile),
                    f"docker://{reference}",
                    f"oci:{self.directory}:base",
                ]
            )
        index = json.loads((self.directory / "index.json").read_text())
        descriptor = index["manifests"][0]
        self.manifest = self._blob(descriptor["digest"])
        self.config = self._blob(self.manifest["config"]["digest"])
        self.layers = list(self.manifest["layers"])

    def _blob(self, digest: str) -> dict[str, Any]:
        return json.loads((self.directory / "blobs" / "sha256" / digest.split(":", 1)[1]).read_text())

    def push_base(self, authfile: Path, tag: str) -> str:
        return push_layout(self.directory, "base", f"{IMAGE_REPO}:{tag}", authfile)


def push_layout(layout: Path, layout_tag: str, destination: str, authfile: Path) -> str:
    """Push one tag of a local OCI layout and return the registry digest it landed on."""
    digest_file = layout / f"digest-{slug(layout_tag)}.txt"
    run_network_command(
        [
            "skopeo",
            "--insecure-policy",
            "copy",
            "--dest-authfile",
            str(authfile),
            "--digestfile",
            str(digest_file),
            f"oci:{layout}:{layout_tag}",
            f"docker://{destination}",
        ],
        attempts=12,
        base_delay=15,
    )
    digest = digest_file.read_text().strip()
    digest_file.unlink(missing_ok=True)
    return digest


def hf_authfile(root: Path, credential_token: str | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "hf-auth.json"
    credential = base64.b64encode(f"hf:{credential_token or token()}".encode()).decode()
    path.write_text(json.dumps({"auths": {"cr.hf.co": {"auth": credential}}}))
    return path


@dataclasses.dataclass(frozen=True)
class SourceFile:
    """Where one image file's bytes come from, pinned by repository revision or archive member."""

    kind: str
    repo: str = ""
    revision: str = ""
    path: str = ""
    archive: str = ""
    member: str = ""
    data: bytes = b""


def fetch_source(source: SourceFile, workdir: Path) -> Path:
    """Materialize one file locally and return its path."""
    if source.kind == "hf":
        return http_fetch(source.repo, source.revision, source.path, workdir)
    if source.kind == "archive":
        archive = hf_hub_download(source.repo, source.archive, repo_type="dataset", revision=source.revision, token=token())
        target = workdir / f"member-{content_sha256(source.member.encode())[:16]}"
        with tarfile.open(archive, "r:*") as handle:
            extracted = handle.extractfile(source.member)
            if extracted is None:
                raise ValueError(f"{source.archive} has no regular file {source.member}")
            target.write_bytes(extracted.read())
        return target
    if source.kind == "inline":
        target = workdir / f"inline-{content_sha256(source.path.encode())[:16]}-{content_sha256(source.data)[:8]}"
        target.write_bytes(source.data)
        return target
    raise ValueError(f"unsupported source kind {source.kind!r}")


def build_layer(entries: list[tuple[str, Path, int]], layer_path: Path) -> tuple[str, str, int, int]:
    """Pack files into one deterministic gzip layer and return (digest, diff_id, size, uncompressed)."""
    directories = set()
    for destination, _, _ in entries:
        parts = destination.strip("/").split("/")[:-1]
        for index in range(1, len(parts) + 1):
            directories.add("/".join(parts[:index]))
    tar_path = layer_path.with_name(layer_path.name.replace(".tar.gz", ".tar"))
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as handle:
        for directory in sorted(directories):
            info = tarfile.TarInfo(directory)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            handle.addfile(info)
        for destination, local, mode in sorted(entries):
            info = tarfile.TarInfo(destination.strip("/"))
            info.size = local.stat().st_size
            info.mode = mode
            info.mtime = 0
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with local.open("rb") as payload:
                handle.addfile(info, payload)
    diff_id = "sha256:" + _file_sha256(tar_path)
    with tar_path.open("rb") as raw, gzip.GzipFile(fileobj=layer_path.open("wb"), mode="wb", mtime=0, compresslevel=3) as packed:
        shutil.copyfileobj(raw, packed, 1 << 20)
    digest = "sha256:" + _file_sha256(layer_path)
    size = layer_path.stat().st_size
    uncompressed = tar_path.stat().st_size
    tar_path.unlink()
    return digest, diff_id, size, uncompressed


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_image(
    layout: Path, base: OciImage, tag: str, layer_path: Path, layer: tuple[str, str, int, int], config_updates: dict[str, Any]
) -> dict[str, Any]:
    """Write one image's layer, config and manifest into an OCI layout and describe them."""
    digest, diff_id, size, _ = layer
    if layout.exists():
        shutil.rmtree(layout)
    (layout / "blobs" / "sha256").mkdir(parents=True)
    (layout / "oci-layout").write_text(json.dumps({"imageLayoutVersion": "1.0.0"}))
    for descriptor in base.layers:
        source = base.directory / "blobs" / "sha256" / descriptor["digest"].split(":", 1)[1]
        target = layout / "blobs" / "sha256" / descriptor["digest"].split(":", 1)[1]
        if not target.exists():
            os.link(source, target)
    shutil.move(layer_path, layout / "blobs" / "sha256" / digest.split(":", 1)[1])
    config = json.loads(json.dumps(base.config))
    config["rootfs"]["diff_ids"].append(diff_id)
    config.setdefault("history", []).append({"created": "1970-01-01T00:00:00Z", "created_by": "env-repair", "comment": tag})
    for key, value in config_updates.items():
        config["config"][key] = value
    config_digest, config_size = write_blob(layout, canonical_json(config))
    manifest = {
        "schemaVersion": 2,
        "mediaType": OCI_MANIFEST_TYPE,
        "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": config_digest, "size": config_size},
        "layers": [*base.layers, {"mediaType": OCI_LAYER_TYPE, "digest": digest, "size": size}],
    }
    manifest_digest, manifest_size = write_blob(layout, canonical_json(manifest))
    index = {
        "schemaVersion": 2,
        "mediaType": OCI_INDEX_TYPE,
        "manifests": [
            {
                "mediaType": OCI_MANIFEST_TYPE,
                "digest": manifest_digest,
                "size": manifest_size,
                "annotations": {"org.opencontainers.image.ref.name": "image"},
            }
        ],
    }
    (layout / "index.json").write_text(json.dumps(index))
    return {
        "tag": tag,
        "layer": {"digest": digest, "diff_id": diff_id, "size": size, "mediaType": OCI_LAYER_TYPE},
        "config": {"digest": config_digest, "size": config_size},
        "manifest": {"digest": manifest_digest, "size": manifest_size},
    }


def push_layer_image(
    base: OciImage,
    authfile: Path,
    tag: str,
    layer_path: Path,
    layer: tuple[str, str, int, int],
    config_updates: dict[str, Any],
) -> str:
    """Add one layer on top of a base image's layers and push the result as a pinned digest."""
    digest = layer[0]
    if DRY_RUN:
        return digest.replace("sha256:", "sha256:dry-")
    layout = BUILD_ROOT / "push" / tag
    write_image(layout, base, tag, layer_path, layer, config_updates)
    remote = push_layout(layout, "image", f"{IMAGE_REPO}:{tag}", authfile)
    shutil.rmtree(layout)
    return remote


def staged_meta(stage_fs: Any, tag: str) -> dict[str, Any] | None:
    path = f"{STAGE}/images/{tag}.json"
    if stage_fs.exists(path):
        return json.loads(read_text(stage_fs, path))
    return None


def materialize_layout(stage_fs: Any, meta: dict[str, Any], layout: Path) -> None:
    """Rebuild a staged complete image's OCI layout from the content-addressed store."""
    if layout.exists():
        shutil.rmtree(layout)
    (layout / "blobs" / "sha256").mkdir(parents=True)
    (layout / "oci-layout").write_text(json.dumps({"imageLayoutVersion": "1.0.0"}))
    manifest = json.loads(download_blob(stage_fs, meta["manifest"]["digest"], layout).read_text())
    for digest in [manifest["config"]["digest"]] + [layer["digest"] for layer in manifest["layers"]]:
        download_blob(stage_fs, digest, layout)
    index = {
        "schemaVersion": 2,
        "mediaType": OCI_INDEX_TYPE,
        "manifests": [
            {
                "mediaType": OCI_MANIFEST_TYPE,
                "digest": meta["manifest"]["digest"],
                "size": meta["manifest"]["size"],
                "annotations": {"org.opencontainers.image.ref.name": "base"},
            }
        ],
    }
    (layout / "index.json").write_text(json.dumps(index))


def stage_blob(fs: Any, path: Path, digest: str) -> None:
    """Upload one content-addressed blob to the staging store once."""
    target = f"{STAGE}/blobs/sha256/{digest.split(':', 1)[1]}"
    if not fs.exists(target):
        fs.put_file(str(path), target)


def stage_layout(fs: Any, layout: Path, meta: dict[str, Any]) -> None:
    """Upload every blob of a complete image layout and record its manifest."""
    for blob in (layout / "blobs" / "sha256").iterdir():
        stage_blob(fs, blob, "sha256:" + blob.name)
    put_json(fs, meta, f"{STAGE}/images/{meta['tag']}.json", layout)


def stage_layer_image(
    fs: Any,
    base: OciImage,
    tag: str,
    layer_path: Path,
    layer: tuple[str, str, int, int],
    config_updates: dict[str, Any],
    base_ref: str,
    base_kind: str,
    base_tag: str,
    source: str,
    pool_task_key: str,
) -> str:
    """Stage one task's image layer in S3 so an authorized job can push it unchanged."""
    layout = BUILD_ROOT / "stage" / tag
    meta = write_image(layout, base, tag, layer_path, layer, config_updates)
    for kind in ("layer", "config", "manifest"):
        digest = meta[kind]["digest"]
        stage_blob(fs, layout / "blobs" / "sha256" / digest.split(":", 1)[1], digest)
    meta.update(
        {
            "kind": "layer",
            "base_ref": base_ref,
            "base_kind": base_kind,
            "base_tag": base_tag,
            "source": source,
            "pool_task_key": pool_task_key,
            "repo": IMAGE_REPO,
        }
    )
    put_json(fs, meta, f"{STAGE}/images/{tag}.json", layout)
    shutil.rmtree(layout)
    return meta["manifest"]["digest"]


def prepare_rootfs_devices(rootfs: Path) -> None:
    """Give a bare rootfs the character devices a package manager expects."""
    import stat

    devices = {"null": (1, 3), "zero": (1, 5), "random": (1, 8), "urandom": (1, 9)}
    directory = rootfs / "dev"
    directory.mkdir(parents=True, exist_ok=True)
    for name, (major, minor) in devices.items():
        target = directory / name
        if target.is_char_device():
            continue
        try:
            if target.exists():
                target.unlink()
            os.mknod(target, stat.S_IFCHR | 0o666, os.makedev(major, minor))
            os.chmod(target, 0o666)
        except OSError:
            with target.open("wb"):
                pass
            os.chmod(target, 0o666)
    # procfs cannot be mounted here; give tools that resolve their own binary a /proc/self/exe.
    proc = rootfs / "proc"
    (proc / "1").mkdir(parents=True, exist_ok=True)
    if not (proc / "self").exists() and not (proc / "self").is_symlink():
        os.symlink("1", proc / "self")
    executable = next(
        (
            candidate
            for candidate in ("/usr/local/cargo/bin/rustup", "/usr/bin/rustup", "/root/.cargo/bin/rustup")
            if (rootfs / candidate.lstrip("/")).exists()
        ),
        "/usr/bin/rustup",
    )
    link = proc / "1" / "exe"
    if not link.is_symlink():
        os.symlink(executable, link)
    # This network has no usable IPv6 route; prefer IPv4 for apt and for getaddrinfo users.
    gai = rootfs / "etc" / "gai.conf"
    preference = "precedence ::ffff:0:0/96 100"
    existing = gai.read_text(encoding="utf-8") if gai.exists() else ""
    if preference not in existing:
        gai.write_text(existing + "\n" + preference + "\n", encoding="utf-8")
    apt_conf = rootfs / "etc" / "apt" / "apt.conf.d"
    apt_conf.mkdir(parents=True, exist_ok=True)
    (apt_conf / "99env-repair-ipv4").write_text(
        'Acquire::ForceIPv4 "true";\nAcquire::http::Timeout "15";\nAcquire::Retries "1";\n', encoding="utf-8"
    )


def chroot_exec(rootfs: Path, command: str, environment: dict[str, str], timeout: int = 900) -> None:
    """Run one shell command inside an unpacked rootfs, with DNS and a writable /tmp."""
    prepare_rootfs_devices(rootfs)
    resolv = rootfs / "etc" / "resolv.conf"
    resolv.parent.mkdir(parents=True, exist_ok=True)
    if Path("/etc/resolv.conf").exists():
        shutil.copy2("/etc/resolv.conf", resolv)
    bwrap = shutil.which("bwrap")
    if bwrap:
        argv = [
            bwrap,
            "--bind",
            str(rootfs),
            "/",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--share-net",
        ]
        for key, value in environment.items():
            argv.extend(["--setenv", key, value])
        argv.extend(["/bin/sh", "-c", "chmod 1777 /tmp; " + command])
    else:
        argv = ["chroot", str(rootfs), "/usr/bin/env", *[f"{key}={value}" for key, value in environment.items()]]
        argv.extend(["/bin/sh", "-c", "chmod 1777 /tmp; " + command])
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if result.returncode == 0:
        return
    if bwrap:
        log.warning("bwrap failed (%s); retrying with plain chroot", result.stderr[-300:].strip())
        argv = ["chroot", str(rootfs), "/usr/bin/env", *[f"{key}={value}" for key, value in environment.items()]]
        argv.extend(["/bin/sh", "-c", "chmod 1777 /tmp; " + command])
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"chroot command failed rc={result.returncode}: {result.stderr[-1500:]}{result.stdout[-800:]}")


def parse_env_pairs(rest: str) -> dict[str, str]:
    """The key/value pairs of one `ENV` instruction, honoring the two accepted forms."""
    pairs: dict[str, str] = {}
    if "=" not in rest:
        key, _, value = rest.partition(" ")
        pairs[key] = unquote(value.strip())
        return pairs
    import shlex

    for item in shlex.split(rest):
        key, _, value = item.partition("=")
        pairs[key] = unquote(value)
    return pairs


def unquote(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def expand(text: str, environment: dict[str, str]) -> str:
    def substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        return environment.get(name, "")

    return re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", substitute, text)


def run_dockerfile_prefix(
    rootfs: Path, instructions: list[str], context: dict[str, Path], authfile: Path
) -> dict[str, str]:
    """Execute the shared build steps of a recipe (ENV/ARG/WORKDIR/COPY/RUN) inside a rootfs."""
    environment = {"PATH": DEFAULT_PATH, "DEBIAN_FRONTEND": "noninteractive", "HOME": "/root"}
    workdir = "/"
    for instruction in instructions:
        head, _, rest = instruction.partition(" ")
        head = head.upper()
        rest = rest.strip()
        if head == "ARG":
            name, _, value = rest.partition("=")
            environment.setdefault(name.strip(), unquote(value))
        elif head == "ENV":
            environment.update({key: expand(value, environment) for key, value in parse_env_pairs(rest).items()})
        elif head == "WORKDIR":
            workdir = expand(rest, environment)
            (rootfs / workdir.lstrip("/")).mkdir(parents=True, exist_ok=True)
        elif head in {"COPY", "ADD"}:
            items = [item for item in rest.split() if not item.startswith("--")]
            sources, destination = items[:-1], items[-1]
            if rest.startswith("["):
                sources, destination = [str(item) for item in json.loads(rest)[:-1]], json.loads(rest)[-1]
            for source in sources:
                local = context[source]
                target = destination if destination.startswith("/") else workdir.rstrip("/") + "/" + destination
                if local.is_dir():
                    shutil.copytree(local, rootfs / target.lstrip("/"), dirs_exist_ok=True)
                else:
                    destination_path = rootfs / target.lstrip("/")
                    if destination.endswith("/") or destination_path.is_dir():
                        destination_path = destination_path / local.name
                    destination_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(local, destination_path)
        elif head == "RUN":
            # The shell expands its own variables; only ARG/ENV values are added to its environment.
            try:
                chroot_exec(rootfs, rest, environment)
            except Exception as error:
                log.warning("build step failed (%s); retrying once", str(error)[-300:])
                chroot_exec(rootfs, rest, environment)
        elif head in {"FROM", "USER", "ENTRYPOINT", "CMD", "LABEL", "EXPOSE", "VOLUME", "STOPSIGNAL", "HEALTHCHECK"}:
            continue
        else:
            raise ValueError(f"unsupported build instruction {head!r}: {instruction[:200]}")
    return environment


def mutate_image(
    tag: str,
    base_reference: str,
    authfile: Path,
    mutate: Any,
    copies: list[tuple[str, Path, int]],
    stage_fs: Any | None = None,
) -> str:
    """Unpack a base image, run one mutation and file set, repack, and push as a pinned digest."""
    work = BUILD_ROOT / "mutate" / tag
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    layout = work / "oci"
    bundle = work / "bundle"
    run_network_command(
        [
            "skopeo",
            "--insecure-policy",
            "copy",
            "--override-os",
            "linux",
            "--override-arch",
            "amd64",
            "--src-authfile",
            str(authfile),
            f"docker://{base_reference}",
            f"oci:{layout}:base",
        ]
    )
    run_command(["umoci", "unpack", "--image", f"{layout}:base", str(bundle)])
    rootfs = bundle / "rootfs"
    mutate(rootfs)
    for destination, local, mode in copies:
        target = rootfs / destination.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, target)
        target.chmod(mode)
    run_command(["umoci", "repack", "--image", f"{layout}:base", str(bundle)])
    if DRY_RUN:
        shutil.rmtree(work, ignore_errors=True)
        return "sha256:dry-" + hashlib.sha256(tag.encode()).hexdigest()
    if stage_fs is not None:
        index = json.loads((layout / "index.json").read_text())
        descriptor = index["manifests"][0]
        # Keep the built base where the per-task jobs will look for it, then stage it.
        cache = BUILD_ROOT / "bases" / slug(f"{IMAGE_REPO}@{descriptor['digest']}")
        if cache.exists():
            shutil.rmtree(cache)
        cache.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(layout), str(cache))
        stage_layout(
            stage_fs,
            cache,
            {
                "kind": "complete",
                "tag": tag,
                "repo": IMAGE_REPO,
                "manifest": {"digest": descriptor["digest"], "size": descriptor["size"]},
            },
        )
        shutil.rmtree(work, ignore_errors=True)
        return descriptor["digest"]
    remote = push_layout(layout, "base", f"{IMAGE_REPO}:{tag}", authfile)
    shutil.rmtree(work)
    return remote


@dataclasses.dataclass
class ImageJob:
    """One digest-pinned image: a base plus the files one task's setup reference names."""

    tag: str
    base_ref: str
    workdir: str
    files: list[tuple[str, SourceFile, int]] = dataclasses.field(default_factory=list)
    pool_task_key: str = ""
    script: str = ""
    workspace_root: str = ""


@dataclasses.dataclass
class SourcePlan:
    """How one held source is delivered, and the rows it covers."""

    source: str
    jobs: list[ImageJob] = dataclasses.field(default_factory=list)
    shared_image: dict[str, str] = dataclasses.field(default_factory=dict)
    unfixable: list[dict[str, str]] = dataclasses.field(default_factory=list)
    notes: str = ""


def declared_environment(value: str) -> dict[str, Any]:
    text = (value or "").strip()
    return json.loads(text) if text.startswith("{") else {"type": "dockerfile", "dockerfile": text}


def base_reference(value: str) -> str:
    document = declared_environment(value)
    kind = document.get("type")
    if kind == "image" and document.get("image"):
        return str(document["image"])
    raise ValueError(f"The row's environment is not a digest-pinned image: {document.get('type')!r}")


def tag_for(prefix: str, key: str) -> str:
    return f"{prefix}-{content_sha256(key.encode())[:12]}"


def hf_tree(api: HfApi, repo: str, revision: str, cache: dict[tuple[str, str], list[Any]]) -> list[Any]:
    key = (repo, revision)
    if key not in cache:
        cache[key] = [
            entry
            for entry in api.list_repo_tree(repo, revision=revision, repo_type="dataset", recursive=True)
            if getattr(entry, "size", None) is not None
        ]
        log.info("listed %s@%s: %d files", repo, revision[:12], len(cache[key]))
    return cache[key]


def cache_text(repo: str, revision: str, path: str, cache: dict[str, str]) -> str:
    key = f"{repo}@{revision}/{path}"
    if key not in cache:
        local = http_fetch(repo, revision, path, Path(tempfile.gettempdir()))
        cache[key] = local.read_text(encoding="utf-8", errors="replace")
    return cache[key]


def plan_hf_dir_source(
    source: str, prefix: str, rows: list[dict[str, Any]], api: HfApi, tree_cache: dict[tuple[str, str], list[Any]]
) -> SourcePlan:
    """One image per task for a source whose setup reference is an HF dataset directory."""
    plan = SourcePlan(source=source)
    text_cache: dict[str, str] = {}
    for row in rows:
        reference = parse_reference(row["ENVIRONMENT_FILES"])
        entries = [
            entry
            for entry in hf_tree(api, reference.repo, reference.revision, tree_cache)
            if entry.path.startswith(reference.path.rstrip("/") + "/")
            and not is_context_excluded(entry.path, reference.path)
        ]
        dockerfile = ""
        dockerfile_path = reference.path.rstrip("/") + "/Dockerfile"
        if any(entry.path == dockerfile_path for entry in hf_tree(api, reference.repo, reference.revision, tree_cache)):
            dockerfile = cache_text(reference.repo, reference.revision, dockerfile_path, text_cache)
        rules = copy_rules(dockerfile)
        workdir = row["WORKDIR"] or "/"
        files: list[tuple[str, SourceFile, int]] = []
        for entry in entries:
            relative = entry.path[len(reference.path.rstrip("/")) + 1 :]
            destination = context_destination(relative, rules) if rules else workdir.rstrip("/") + "/" + relative
            if destination is None:
                continue
            files.append(
                (
                    "/" + destination.lstrip("/"),
                    SourceFile(kind="hf", repo=reference.repo, revision=reference.revision, path=entry.path),
                    0o644,
                )
            )
        plan.jobs.append(
            ImageJob(
                tag=tag_for(prefix, row["POOL_TASK_KEY"]),
                base_ref=base_reference(row["ENVIRONMENT"]),
                workdir=workdir,
                files=files,
                pool_task_key=row["POOL_TASK_KEY"],
            )
        )
    return plan


def plan_database_images(
    rows: list[dict[str, Any]], api: HfApi, tree_cache: dict[tuple[str, str], list[Any]]
) -> dict[tuple[str, str, str], list[tuple[str, SourceFile, int]]]:
    """Group one source's rows by the database directory their build context is, flattened as its recipe copies it."""
    groups: dict[tuple[str, str, str], list[tuple[str, SourceFile, int]]] = {}
    for row in rows:
        reference = parse_reference(row["ENVIRONMENT_FILES"])
        root = reference.path.rstrip("/") + "/"
        key = (reference.repo, reference.revision, root)
        if key in groups:
            continue
        entries = [
            entry
            for entry in hf_tree(api, reference.repo, reference.revision, tree_cache)
            if entry.path.startswith(root) and not is_context_excluded(entry.path, root)
        ]
        groups[key] = [
            (
                "/workspace/" + entry.path[len(root) :],
                SourceFile(kind="hf", repo=reference.repo, revision=reference.revision, path=entry.path),
                0o644,
            )
            for entry in entries
        ]
    return groups


def programgym_profile(dockerfile: str) -> bytes:
    """The `/etc/profile.d` file the recipe's harbor step writes: the recipe's environment, exported."""
    import shlex

    environment = {"PATH": DEFAULT_PATH}
    arguments: dict[str, str] = {}
    for instruction in docker_instructions(dockerfile):
        head, _, rest = instruction.partition(" ")
        head = head.upper()
        if head == "ENV":
            for key, value in parse_env_pairs(rest).items():
                environment[key] = expand(value, {**arguments, **environment})
        elif head == "ARG":
            name, _, value = rest.partition("=")
            arguments.setdefault(name.strip(), unquote(value))
    # `download.sh` resolves the toolchain and pins it; with the baked Go this keeps GOROOT and PATH,
    # and the recipe then switches HOME to the unprivileged agent user.
    environment["GOTOOLCHAIN"] = "local"
    environment["HOME"] = "/home/agent"
    environment.setdefault("LD_LIBRARY_PATH", "/opt/gcc-13/libexec")
    lines = ["# Environment prepared by the ProgramGym recipe's harbor step"] + [
        f"export {key}={shlex.quote(value)}" for key, value in sorted(environment.items()) if "\n" not in value
    ]
    return ("\n".join(lines) + "\n").encode()


def programgym_workspace_members(archive_local: Path) -> list[tuple[str, bytes, int]]:
    """The starting workspace the recipe adds, minus the files its cleanup step removes."""
    members: list[tuple[str, bytes, int]] = []
    with tarfile.open(archive_local, "r:*") as handle:
        for member in handle.getmembers():
            if not member.isfile():
                continue
            name = member.name.lstrip("./")
            if name == "reference/build.sh" or name.startswith(".programgym_build_env/"):
                continue
            payload = handle.extractfile(member)
            members.append((name, payload.read() if payload else b"", member.mode & 0o777))
    return members


def collect_programgym(
    rows: list[dict[str, Any]],
    api: HfApi,
    tree_cache: dict[tuple[str, str], list[Any]],
    text_cache: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Per task: its own workspace, reference executable and the shared toolchain recipe it builds on."""
    tasks: list[dict[str, Any]] = []
    variants: dict[str, list[str]] = {}
    for done, row in enumerate(rows, start=1):
        reference = parse_reference(row["ENVIRONMENT_FILES"])
        task_dir = reference.path.rstrip("/")
        dockerfile = cache_text(
            reference.repo, reference.revision, f"{task_dir}/environment/Dockerfile", text_cache
        )
        instructions = docker_instructions(dockerfile)
        split = 0
        for index, instruction in enumerate(instructions):
            head, _, rest = instruction.partition(" ")
            if head.upper() in {"ADD", "COPY"} and not rest.startswith("--from"):
                sources = rest.split()[:-1]
                if any(not source.endswith("programgym-go.tar.gz") for source in sources):
                    split = index
                    break
        prefix = "\n".join(instructions[:split])
        variant = content_sha256(prefix.encode())
        variants.setdefault(variant, docker_instructions(prefix))
        workspace = hf_hub_download(
            reference.repo,
            f"{task_dir}/environment/workspace.tar.gz",
            repo_type="dataset",
            revision=reference.revision,
            token=token(),
        )
        tasks.append(
            {
                "pool_task_key": row["POOL_TASK_KEY"],
                "repo": reference.repo,
                "revision": reference.revision,
                "task_dir": task_dir,
                "dockerfile": dockerfile,
                "variant": variant,
                "base": from_reference(instructions),
                "workspace": workspace,
            }
        )
        if done % 250 == 0:
            log.info("collected %d/%d ProgramGym tasks", done, len(rows))
    return tasks, variants


def plan_programgym(tasks: list[dict[str, Any]], variant_images: dict[str, str]) -> SourcePlan:
    """One image per task: the shared toolchain recipe plus the task's own workspace and executable."""
    result = SourcePlan(
        source=SOURCE_PROGRAMGYM,
        notes="the image carries the shared Go toolchain, the task workspace and its reference executable; "
        "the recipe's build-time module prefetch is not baked because the sandbox has network; the "
        "Debian/Ubuntu toolchain recipes' exact apt version pins are relaxed to the versions the "
        "archive still serves, because the pinned versions are gone",
    )
    for task in tasks:
        files: list[tuple[str, SourceFile, int]] = [
            (
                "/etc/profile.d/programgym_download_env.sh",
                SourceFile(
                    kind="inline", path="programgym_download_env.sh", data=programgym_profile(task["dockerfile"])
                ),
                0o644,
            ),
            (
                "/workspace/executable",
                SourceFile(
                    kind="hf",
                    repo=task["repo"],
                    revision=task["revision"],
                    path=f"{task['task_dir']}/environment/executable",
                ),
                0o111,
            ),
        ]
        for name, payload, mode in programgym_workspace_members(Path(task["workspace"])):
            files.append(("/workspace/" + name, SourceFile(kind="inline", path=name, data=payload), mode))
        result.jobs.append(
            ImageJob(
                tag=tag_for("programgym", task["pool_task_key"]),
                base_ref=variant_images[task["variant"]],
                workdir="/workspace",
                files=files,
                pool_task_key=task["pool_task_key"],
            )
        )
    return result


def webuniverse_inline_map(archive_local: Path, root: str) -> str:
    """The build context of one archive task as the pool's inline map: path to UTF-8 text or base64 bytes."""
    import base64

    payload: dict[str, str] = {}
    with tarfile.open(archive_local, "r:*") as handle:
        for member in handle.getmembers():
            if not member.isfile() or not member.name.startswith(root):
                continue
            relative = member.name[len(root) :]
            if is_context_excluded(member.name, root):
                continue
            data = handle.extractfile(member)
            raw = data.read() if data else b""
            try:
                payload[relative] = raw.decode("utf-8")
            except UnicodeDecodeError:
                payload[relative] = "base64:" + base64.b64encode(raw).decode("ascii")
    return json.dumps(payload, ensure_ascii=False)


def webuniverse_members(archive_local: Path, root: str, rules: list[tuple[str, str]]) -> list[tuple[str, str, bytes, int]]:
    """The files the recipe copies into the image, as (destination, context path, bytes, mode)."""
    members: list[tuple[str, str, bytes, int]] = []
    with tarfile.open(archive_local, "r:*") as handle:
        for member in handle.getmembers():
            if not member.isfile() or not member.name.startswith(root):
                continue
            if is_context_excluded(member.name, root):
                continue
            relative = member.name[len(root) :]
            destination = context_destination(relative, rules)
            if destination is None:
                continue
            data = handle.extractfile(member)
            members.append(("/" + destination.lstrip("/"), relative, data.read() if data else b"", member.mode & 0o777 or 0o644))
    return members


def collect_webuniverse(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]], list[dict[str, str]]]:
    """Resolve each archive's build directory and decide whether its context is inlined or imaged."""
    infos: list[dict[str, Any]] = []
    variants: dict[str, list[str]] = {}
    unfixable: list[dict[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(probe_webuniverse, row["ENVIRONMENT_FILES"]) for row in rows]
        for done, (row, future) in enumerate(zip(rows, futures, strict=True), start=1):
            try:
                result = future.result()
            except Exception as error:
                unfixable.append(
                    {"pool_task_key": row["POOL_TASK_KEY"], "reason": f"fetch_failed: {error!r}"[:400], "archive": ""}
                )
                continue
            if not result.get("root"):
                unfixable.append(
                    {
                        "pool_task_key": row["POOL_TASK_KEY"],
                        "reason": f"no_environment_directory: layout {result.get('layout', [])[:6]}",
                        "archive": result.get("archive", ""),
                    }
                )
                continue
            rules = result.get("copy_rules", [])
            members = webuniverse_members(Path(result["archive_local"]), result["root"], rules)
            total = sum(len(payload) for _, _, payload, _ in members)
            largest = max((len(payload) for _, _, payload, _ in members), default=0)
            if not members:
                mode = "empty"
            elif largest <= INLINE_FILE_BYTES and total <= INLINE_TASK_BYTES:
                mode = "inline"
            else:
                mode = "image"
            # The row's own recipe is the pool's rewritten one (public node base); the archive keeps the
            # upstream private base image, so use the row's Dockerfile for the build steps.
            document = declared_environment(row["ENVIRONMENT"])
            dockerfile = str(document.get("dockerfile") or "")
            if not dockerfile:
                dockerfile = result.get("dockerfile", "")
            instructions = docker_instructions(dockerfile)
            seen_copy = False
            pre_copy: list[str] = []
            post_runs: list[str] = []
            for instruction in instructions:
                head = instruction.partition(" ")[0].upper()
                if head in {"COPY", "ADD"}:
                    seen_copy = True
                elif seen_copy:
                    if head == "RUN":
                        post_runs.append(instruction.partition(" ")[2])
                else:
                    pre_copy.append(instruction)
            variant = content_sha256("\n".join(pre_copy).encode())
            variants.setdefault(variant, pre_copy)
            infos.append(
                {
                    "pool_task_key": row["POOL_TASK_KEY"],
                    "archive": result.get("archive", ""),
                    "archive_local": result["archive_local"],
                    "root": result["root"],
                    "mode": mode,
                    "members": members,
                    "variant": variant,
                    "workdir": row["WORKDIR"] or "/workspace",
                    "script": " && ".join(post_runs),
                }
            )
            if done % 500 == 0:
                log.info("resolved %d/%d WebUniverse archives", done, len(rows))
    return infos, variants, unfixable


def webuniverse_jobs(infos: list[dict[str, Any]], variant_images: dict[str, str]) -> list[ImageJob]:
    jobs: list[ImageJob] = []
    for info in infos:
        if info["mode"] != "image" or info["variant"] not in variant_images:
            continue
        files = [
            (
                destination,
                SourceFile(kind="inline", path=context, data=payload),
                mode,
            )
            for destination, context, payload, mode in info["members"]
        ]
        jobs.append(
            ImageJob(
                tag=tag_for("webuniverse", info["pool_task_key"]),
                base_ref=variant_images[info["variant"]],
                workdir=info["workdir"],
                files=files,
                pool_task_key=info["pool_task_key"],
                script=info.get("script", ""),
                workspace_root="workspace",
            )
        )
    return jobs


def officel_seed_files(repo: str, revision: str, parquet: str) -> dict[tuple[int, str], bytes]:
    """The decoded seed files of one OfficeRL pointer parquet, keyed by row and file name."""
    local = hf_hub_download(repo, parquet, repo_type="dataset", revision=revision, token=token())
    table = pq.read_table(local, columns=["extra_info"])
    files: dict[tuple[int, str], bytes] = {}
    for row_idx, raw in enumerate(table.column("extra_info").to_pylist()):
        info = json.loads(raw) if isinstance(raw, str) else raw
        task = (info.get("tools_kwargs") or {}).get("task") or {}
        if isinstance(task, str):
            task = json.loads(task)
        metadata = task.get("metadata") or {}
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        for seed in metadata.get("seed_files") or []:
            if seed.get("content_b64"):
                files[(row_idx, str(seed.get("name")))] = base64.b64decode(seed["content_b64"])
    return files


def plan_officerl(rows: list[dict[str, Any]]) -> SourcePlan:
    """One image per task: the OfficeRL runtime plus the seed file too large for the inline budget."""
    plan = SourcePlan(source=SOURCE_OFFICERL)
    cache: dict[tuple[str, str, str], dict[tuple[int, str], bytes]] = {}
    for row in rows:
        parsed = json.loads(row["ENVIRONMENT_FILES"])
        files: list[tuple[str, SourceFile, int]] = []
        for path, content in parsed.items():
            if path == "__hf_seed_files__" or not isinstance(content, str):
                continue
            payload = (
                base64.b64decode(content[len("base64:") :])
                if content.startswith("base64:")
                else content.encode()
            )
            files.append((path, SourceFile(kind="inline", path=path.rsplit("/", 1)[-1], data=payload), 0o644))
        for entry in parsed.get("__hf_seed_files__") or []:
            key = (str(entry["hf_repo"]), str(entry["revision"]), str(entry["parquet"]))
            if key not in cache:
                cache[key] = officel_seed_files(*key)
            payload = cache[key].get((int(entry["row_idx"]), str(entry["seed_file_name"])))
            if payload is None:
                raise ValueError(f"OfficeRL seed file {entry['seed_file_name']} is absent from its parquet")
            path = str(entry["path"])
            files.append((path, SourceFile(kind="inline", path=path.rsplit("/", 1)[-1], data=payload), 0o644))
        plan.jobs.append(
            ImageJob(
                tag=tag_for("officerl", row["POOL_TASK_KEY"]),
                base_ref=base_reference(row["ENVIRONMENT"]),
                workdir=row["WORKDIR"] or "/workspace",
                files=files,
                pool_task_key=row["POOL_TASK_KEY"],
            )
        )
    return plan


def build_job(job: ImageJob, bases: dict[str, OciImage], authfile: Path) -> tuple[str, int]:
    """Materialize one task's files, pack them as one layer, and push the image."""
    work = Path(tempfile.mkdtemp(prefix="job-", dir=BUILD_ROOT))
    try:
        entries: list[tuple[str, Path, int]] = []
        for destination, source, mode in job.files:
            entries.append((destination, fetch_source(source, work), mode))
        layer_path = work / "layer.tar.gz"
        layer = build_layer(entries, layer_path)
        digest = push_layer_image(bases[job.base_ref], authfile, job.tag, layer_path, layer, {"WorkingDir": job.workdir})
        return digest, layer[3]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def job_workspace_entries(job: ImageJob, work: Path) -> list[tuple[str, Path, int]]:
    """Lay a task's build context out in a real directory, run its remaining recipe, and list the image files."""
    workspace = work / "workspace"
    context = work / "context"
    workspace.mkdir(parents=True, exist_ok=True)
    context.mkdir(parents=True, exist_ok=True)
    for destination, source, mode in job.files:
        local = fetch_source(source, work)
        cleaned = destination.strip("/")
        if cleaned.startswith(job.workspace_root + "/") or cleaned == job.workspace_root:
            target = workspace / cleaned[len(job.workspace_root) :].lstrip("/")
        else:
            target = context / cleaned
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, target)
        target.chmod(mode)
    if job.script:
        command = job.script.replace("/workspace", str(workspace)).replace("/tmp/", str(context / "tmp") + "/")
        environment = os.environ.copy()
        environment.update(
            {
                "HOME": str(context),
                "npm_config_cache": str(context / ".npm"),
                "PIP_CACHE_DIR": str(context / ".pip"),
                "GIT_CONFIG_GLOBAL": str(context / ".gitconfig"),
            }
        )
        if "git commit" in command and not (workspace / ".git").exists():
            subprocess.run(["git", "init", "-q"], cwd=workspace, check=True, env=environment)
            subprocess.run(["git", "config", "user.email", "agent@local"], cwd=workspace, check=True, env=environment)
            subprocess.run(["git", "config", "user.name", "Agent"], cwd=workspace, check=True, env=environment)
        result = subprocess.run(["bash", "-lc", command], cwd=workspace, env=environment, capture_output=True, text=True, timeout=1800)
        if result.returncode != 0:
            raise RuntimeError(f"{job.tag}: recipe step failed rc={result.returncode}: {result.stderr[-800:]}{result.stdout[-300:]}")
    entries: list[tuple[str, Path, int]] = []
    for path in sorted(workspace.rglob("*")):
        if path.is_dir():
            continue
        relative = path.relative_to(workspace)
        resolved = path.resolve() if path.is_symlink() else path
        if not resolved.is_file():
            continue
        mode = path.lstat().st_mode & 0o777 or 0o644
        entries.append(("/workspace/" + str(relative), resolved, mode))
    return entries


def stage_job(
    job: ImageJob,
    bases: dict[str, OciImage],
    authfile: Path,
    fs: Any,
    base_meta: dict[str, dict[str, str]],
    source: str,
) -> tuple[str, int]:
    """Stage one task's image layer in S3 without pushing it."""
    if fs is not None:
        existing = staged_meta(fs, job.tag)
        if existing is not None:
            return existing["manifest"]["digest"], int(existing["layer"]["size"])
    work = Path(tempfile.mkdtemp(prefix="job-", dir=BUILD_ROOT))
    try:
        if job.script:
            entries = job_workspace_entries(job, work)
        else:
            entries = []
            for destination, file_source, mode in job.files:
                entries.append((destination, fetch_source(file_source, work), mode))
        layer_path = work / "layer.tar.gz"
        layer = build_layer(entries, layer_path)
        info = base_meta.get(job.base_ref, {"kind": "registry", "tag": ""})
        digest = stage_layer_image(
            fs,
            bases[job.base_ref],
            job.tag,
            layer_path,
            layer,
            {"WorkingDir": job.workdir},
            job.base_ref,
            info["kind"],
            info["tag"],
            source,
            job.pool_task_key,
        )
        return digest, layer[3]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def unpacked_image_bytes(
    reference: str, authfile: Path, directory: Path, layout: Path | None = None
) -> int:
    """The disk one base image occupies after unpack: measured by unpacking, or summed from its layers."""
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    if layout is None:
        layout = directory / "oci"
        run_command(
            [
                "skopeo",
                "--insecure-policy",
                "copy",
                "--override-os",
                "linux",
                "--override-arch",
                "amd64",
                "--src-authfile",
                str(authfile),
                f"docker://{reference}",
                f"oci:{layout}:base",
            ]
        )
    bundle = directory / "bundle"
    unpacked = run_command(["umoci", "unpack", "--image", f"{layout}:base", str(bundle)], check=False)
    if unpacked.returncode == 0:
        total = 0
        for path in (bundle / "rootfs").rglob("*"):
            if path.is_symlink():
                continue
            try:
                total += path.lstat().st_size
            except OSError:
                continue
        shutil.rmtree(directory, ignore_errors=True)
        return total
    log.info("umoci cannot unpack %s; retrying after converting its layers to gzip", reference)
    converted = directory / "gzip"
    converted_ok = run_command(
        [
            "skopeo",
            "--insecure-policy",
            "copy",
            "--override-os",
            "linux",
            "--override-arch",
            "amd64",
            "--src-authfile",
            str(authfile),
            "--dest-compress-format",
            "gzip",
            f"docker://{reference}",
            f"oci:{converted}:base",
        ],
        check=False,
    )
    if converted_ok.returncode == 0:
        gz_bundle = directory / "gzip-bundle"
        unpacked_gz = run_command(["umoci", "unpack", "--image", f"{converted}:base", str(gz_bundle)], check=False)
        if unpacked_gz.returncode == 0:
            total = 0
            for path in (gz_bundle / "rootfs").rglob("*"):
                if path.is_symlink():
                    continue
                try:
                    total += path.lstat().st_size
                except OSError:
                    continue
            shutil.rmtree(directory, ignore_errors=True)
            return total
    index = json.loads((layout / "index.json").read_text())
    manifest = json.loads((layout / "blobs" / "sha256" / index["manifests"][0]["digest"].split(":", 1)[1]).read_text())
    # A last resort: a compressed layer's unpacked size is at least its own size and usually about twice it.
    estimate = int(sum(int(layer.get("size", 0)) for layer in manifest["layers"]) * 2)
    log.info("measuring %s by layer-size estimate: %d bytes", reference, estimate)
    shutil.rmtree(directory, ignore_errors=True)
    return estimate


def execute_jobs(
    plans: list[SourcePlan],
    authfile: Path,
    concurrency: int,
    results: dict[str, Any],
    stage_fs: Any | None = None,
    base_meta: dict[str, dict[str, str]] | None = None,
) -> None:
    """Build every queued image on its base and record the digest each row will reference."""
    jobs: list[tuple[SourcePlan, ImageJob]] = []
    for plan in plans:
        jobs.extend((plan, job) for job in plan.jobs)
    bases: dict[str, OciImage] = {}
    for index, reference in enumerate(sorted({job.base_ref for _, job in jobs})):
        image = OciImage(BUILD_ROOT / "bases", reference, authfile)
        if stage_fs is None and not DRY_RUN and not reference.startswith(IMAGE_REPO + "@"):
            # The base lives in another repository, so make its blobs present in ours once.
            image.push_base(authfile, f"base-{slug(reference)}-{index}")
        bases[reference] = image
        results["base_unpacked_bytes"][reference] = unpacked_image_bytes(
            reference,
            authfile,
            BUILD_ROOT / "measure" / f"{index}-{slug(reference)}",
            layout=image.directory,
        )
        log.info("base %s occupies %d bytes unpacked", reference, results["base_unpacked_bytes"][reference])
    log.info("Building %d images on %d distinct bases", len(jobs), len(bases))
    meta = base_meta or {}
    done = 0

    def run(job: ImageJob, source: str) -> tuple[str, int]:
        if stage_fs is None:
            return build_job(job, bases, authfile)
        return stage_job(job, bases, authfile, stage_fs, meta, source)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(run, job, plan.source): (plan, job) for plan, job in jobs}
        for future in concurrent.futures.as_completed(futures):
            plan, job = futures[future]
            try:
                digest, bytes_used = future.result()
            except Exception as error:
                log.error("image %s failed: %s", job.tag, error)
                results["unfixable"].setdefault(plan.source, []).append(
                    {"pool_task_key": job.pool_task_key, "reason": f"image_build_failed: {error}"[:600]}
                )
                continue
            plan.shared_image[job.tag] = digest
            entry = results["sources"].setdefault(plan.source, {"images": {}})
            entry["images"][job.tag] = digest
            entry.setdefault("layer_bytes", {})[job.tag] = bytes_used
            entry.setdefault("disk_bytes", {})[job.tag] = (
                bytes_used + results["base_unpacked_bytes"][job.base_ref]
            )
            entry.setdefault("keys", {})[job.tag] = job.pool_task_key
            done += 1
            if done % 100 == 0:
                log.info("built %d/%d images", done, len(jobs))


def put_file(fs: Any, local: Path, remote: str) -> None:
    fs.put_file(str(local), remote)


def backup(fs: Any, path: str, workdir: Path) -> str:
    """Keep the pre-repair revision of an object once, under env_repair/backup."""
    target = f"{BACKUP}/{path.rsplit('/', 1)[-1]}"
    if not fs.exists(target):
        local = workdir / f"backup_{path.rsplit('/', 1)[-1]}"
        if not local.exists():
            fs.get_file(path, str(local))
        put_file(fs, local, target)
        log.info("Backed up %s to %s", path, target)
    return target


def rewrite_shards(fs: Any, pool_path: str, pool_revision: str, workdir: Path) -> dict[str, Any]:
    """Point the shards table at the repaired pool."""
    shards = read_parquet(fs, SHARDS)
    columns = {name: shards.column(name).to_pylist() for name in shards.column_names}
    columns["pool"] = [pool_path] * len(columns["pool"])
    columns["pool_revision"] = [pool_revision] * len(columns["pool_revision"])
    table = pa.table(columns, schema=shards.schema)
    local = workdir / "shards.parquet"
    pq.write_table(table, local, compression="zstd")
    put_file(fs, local, SHARDS)
    return {
        "shards": table.num_rows,
        "execution_regions": dict(collections.Counter(columns["execution_region"])),
        "regions": dict(collections.Counter(columns["region"])),
        "sha256": _file_sha256(local),
    }


def rewrite_assignments(fs: Any, workdir: Path) -> dict[str, Any]:
    local = workdir / "assignments.parquet"
    fs.get_file(ASSIGNMENTS, str(local))
    table = pq.read_table(local)
    return {"assignments": table.num_rows, "sha256": _file_sha256(local)}


def rewrite_manifest(fs: Any, pool_path: str, pool_revision: str, syntax: dict[str, Any], workdir: Path) -> dict[str, Any]:
    manifest = json.loads(read_text(fs, MANIFEST))
    manifest["pool"] = pool_path
    manifest["filtered_parquet"] = pool_path
    manifest["pool_revision"] = pool_revision
    manifest["env_repair"] = syntax.get("env_repair") or syntax.get("env_repair_inline")
    for row in manifest["shard_rows"]:
        row["pool"] = pool_path
        row["pool_revision"] = pool_revision
    local = workdir / "shard_manifest.json"
    local.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    put_file(fs, local, MANIFEST)
    return {"shard_rows": len(manifest["shard_rows"]), "sha256": _file_sha256(local)}


def rewrite_audit(fs: Any, pool_revision: str, syntax: dict[str, Any], workdir: Path) -> dict[str, Any]:
    audit = json.loads(read_text(fs, AUDIT))
    audit["filtered_parquet"] = POOL_V3
    audit["filtered_parquet_sha256"] = pool_revision
    audit["env_repair"] = syntax.get("env_repair") or syntax.get("env_repair_inline")
    if "shards" in syntax:
        audit["shards"]["parquet_sha256"] = syntax["shards"]["sha256"]
        audit["shards"]["execution_regions"] = syntax["shards"]["execution_regions"]
    if "assignments" in syntax:
        audit["assignments"] = syntax["assignments"]
    local = workdir / "pool_audit.json"
    local.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    put_file(fs, local, AUDIT)
    return {"sha256": _file_sha256(local)}


def replace_markdown_section(text: str, heading: str, body: str, before: str) -> str:
    marker = f"## {heading}"
    while marker in text:
        start = text.index(marker)
        rest = text[start + len(marker) :]
        match = re.search(r"^## ", rest, flags=re.MULTILINE)
        text = text[:start] + rest[match.start() :] if match else text[:start]
    anchor = f"## {before}"
    if anchor not in text:
        raise ValueError(f"The README has no `{anchor}` heading to insert before")
    index = text.index(anchor)
    return text[:index] + f"{marker}\n\n{body.strip()}\n\n" + text[index:]


def rewrite_readme(fs: Any, pool_revision: str, syntax: dict[str, Any], workdir: Path) -> dict[str, Any]:
    text = read_text(fs, README)
    repair = syntax["env_repair"]
    counts = repair["per_source"]
    unfixable = repair["unfixable"]
    rows = sum(int(value) for value in counts.values())
    table = [
        f"| `{source}` | {int(count):,} | {int(unfixable.get(source, 0)):,} |" for source, count in sorted(counts.items())
    ]
    modes = repair.get("webuniverse_modes", {})
    section = (
        f"{rows:,} held rows are repaired. Most now reference a digest-pinned environment image built\n"
        "from their own setup files instead of an external directory or archive, and carry no\n"
        "`ENVIRONMENT_FILES`. A WebUniverse task whose archive carries no setup files keeps its own\n"
        f"recipe with the dead reference cleared ({modes.get('empty', 0):,} rows), and one whose files fit\n"
        f"the inline budget carries them inline ({modes.get('inline', 0):,} rows); the remaining\n"
        f"{modes.get('image', 0):,} WebUniverse tasks get an image.\n"
        "Each image holds the per-task subset the reference names, placed where the task's own recipe\n"
        "puts it. The declared CPU, memory and disk are unchanged, and every image fits the 10 GB\n"
        "Daytona disk cap. Rows in a source whose build context is one small shared asset set point at\n"
        "one image per database directory (six-gym-sqlite 13 files, 552 MB in all; six-gym-pg 134 files,\n"
        "313 MB in all), so each task's `/workspace` holds exactly the database its recipe copies.\n"
        "Sources whose per-task content does not fit one image get one bounded image per task, so a\n"
        "sandbox pulls only its own task's assets.\n\n"
        "| source | rows repaired | rows left unfixable |\n| --- | ---: | ---: |\n"
        + "\n".join(table)
        + "\n\n`WebUniverse-NSL/WebUniverse-Env (fuzzed)` references name a subpath most archives do\n"
        "not contain; each archive's real `environment/` directory was resolved and the task built\n"
        "from it. A task whose archive has no `environment/` directory stays unfixable with its\n"
        "archive layout recorded in `env_repair_report.json`. The image repository is\n"
        f"`{repair['image_repo']}` and every row pins a manifest digest.\n"
    )
    text = replace_markdown_section(text, "Held setup references", section, "Eval rule")
    local = workdir / "README.md"
    local.write_text(text, encoding="utf-8")
    put_file(fs, local, README)
    return {"sha256": _file_sha256(local)}


def inline_map(value: str) -> dict[str, str] | None:
    """The staged files of a row, or None when the row keeps an external reference."""
    text = (value or "").strip()
    if not text.startswith("{"):
        return None
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        return None
    if "__hf_seed_files__" in parsed or not all(isinstance(item, str) for item in parsed.values()):
        return None
    return parsed


def copy_source_satisfied(source: str, staged: list[str]) -> bool:
    if source in {".", "./"}:
        return True
    cleaned = source.lstrip("./")
    prefix = cleaned.rstrip("/")
    # Docker treats a copied directory's contents as the copy, whether or not the source ends in `/`.
    return any(key == prefix or key.startswith(prefix + "/") for key in staged)


def strip_leading(keys: list[str], prefix: str) -> list[str]:
    return [key[len(prefix) :] if key.startswith(prefix) else key for key in keys]


def required_sources(
    rules: list[tuple[str, str]], keys: list[str]
) -> tuple[list[str], list[str], str]:
    """Which COPY sources are missing as staged, which remain after stripping `environment/`, and that prefix."""
    missing = [source for source, _ in rules if not copy_source_satisfied(source, keys)]
    if not missing:
        return [], [], ""
    stripped = strip_leading(keys, "environment/")
    remaining = [source for source in missing if not copy_source_satisfied(source, stripped)]
    return missing, remaining, "environment/"


def download_blob(fs: Any, digest: str, layout: Path) -> Path:
    """Link one staged blob into a layout, fetching it into a shared local cache once."""
    hexdigest = digest.split(":", 1)[1]
    cache = BUILD_ROOT / "blob-cache" / "sha256"
    cache.mkdir(parents=True, exist_ok=True)
    cached = cache / hexdigest
    if not cached.exists():
        handle, temporary = tempfile.mkstemp(dir=cache, prefix="blob-")
        os.close(handle)
        fs.get_file(f"{STAGE}/blobs/sha256/{hexdigest}", temporary)
        os.replace(temporary, cached)
    target = layout / "blobs" / "sha256" / hexdigest
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.link(cached, target)
    return target


_PULLED_BASES: dict[str, Path] = {}
_PULL_LOCK = threading.Lock()


def pull_registry_base(reference: str, authfile: Path) -> Path:
    """Pull one registry base into a shared layout once; every image that uses it links its blobs."""
    with _PULL_LOCK:
        cached = _PULLED_BASES.get(reference)
        if cached is not None:
            return cached
        directory = BUILD_ROOT / "pull-bases" / slug(reference)
        directory.parent.mkdir(parents=True, exist_ok=True)
        if not (directory / "oci-layout").is_file():
            if directory.exists():
                shutil.rmtree(directory)
            run_network_command(
                [
                    "skopeo",
                    "--insecure-policy",
                    "copy",
                    "--override-os",
                    "linux",
                    "--override-arch",
                    "amd64",
                    "--src-authfile",
                    str(authfile),
                    f"docker://{reference}",
                    f"oci:{directory}:base",
                ]
            )
        _PULLED_BASES[reference] = directory
        return directory


def push_staged_image(
    fs: Any, meta: dict[str, Any], authfile: Path, workdir: Path
) -> str:
    """Rebuild one staged image's OCI layout and push it, proving it lands on the recorded digest."""
    tag = meta["tag"]
    layout = workdir / f"push-{slug(tag)}"
    if layout.exists():
        shutil.rmtree(layout)
    (layout / "blobs" / "sha256").mkdir(parents=True)
    (layout / "oci-layout").write_text(json.dumps({"imageLayoutVersion": "1.0.0"}))
    if meta["kind"] == "complete":
        manifest = json.loads(download_blob(fs, meta["manifest"]["digest"], layout).read_text())
        needed = [manifest["config"]["digest"]] + [layer["digest"] for layer in manifest["layers"]]
    else:
        if meta["base_kind"] == "staged":
            base_meta = json.loads(read_text(fs, f"{STAGE}/images/{meta['base_tag']}.json"))
            base_manifest = json.loads(download_blob(fs, base_meta["manifest"]["digest"], layout).read_text())
            for layer in base_manifest["layers"]:
                download_blob(fs, layer["digest"], layout)
        else:
            pull = pull_registry_base(meta["base_ref"], authfile)
            for blob in (pull / "blobs" / "sha256").iterdir():
                target = layout / "blobs" / "sha256" / blob.name
                if not target.exists():
                    os.link(blob, target)
        needed = [meta["config"]["digest"], meta["layer"]["digest"], meta["manifest"]["digest"]]
    for digest in needed:
        download_blob(fs, digest, layout)
    index = {
        "schemaVersion": 2,
        "mediaType": OCI_INDEX_TYPE,
        "manifests": [
            {
                "mediaType": OCI_MANIFEST_TYPE,
                "digest": meta["manifest"]["digest"],
                "size": meta["manifest"]["size"],
                "annotations": {"org.opencontainers.image.ref.name": "image"},
            }
        ],
    }
    (layout / "index.json").write_text(json.dumps(index))
    remote = push_layout(layout, "image", f"{meta['repo']}:{tag}", authfile)
    shutil.rmtree(layout, ignore_errors=True)
    if remote != meta["manifest"]["digest"]:
        raise ValueError(f"{tag} pushed as {remote} but the staged digest is {meta['manifest']['digest']}")
    return remote


def push_staged(stage_fs: Any, concurrency: int) -> dict[str, Any]:
    """Push every staged image, toolchain bases first so per-task layers reuse their blobs."""
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    authfile = hf_authfile(BUILD_ROOT, push_token())
    paths = list(stage_fs.glob(f"{STAGE.replace('s3://', '')}/images/*.json"))
    metas = [json.loads(read_text(stage_fs, f"s3://{path}")) for path in paths]
    pushed_paths = list(stage_fs.glob(f"{STAGE.replace('s3://', '')}/pushed/*.json"))
    already = {json.loads(read_text(stage_fs, f"s3://{path}"))["tag"] for path in pushed_paths}
    if already:
        log.info("skipping %d images already pushed", len(already))
        metas = [meta for meta in metas if meta["tag"] not in already]
    complete = sorted((meta for meta in metas if meta["kind"] == "complete"), key=lambda meta: meta["tag"])
    layers = sorted((meta for meta in metas if meta["kind"] == "layer"), key=lambda meta: meta["tag"])
    registry_bases = sorted(
        {meta["base_ref"] for meta in layers if meta["base_kind"] != "staged"}
    )
    for reference in registry_bases:
        pull_registry_base(reference, authfile)
        log.info("pulled base %s for pushing", reference)
    log.info("Pushing %d staged toolchain images, then %d task images", len(complete), len(layers))
    done = 0

    def run(group: list[dict[str, Any]], workers: int) -> None:
        nonlocal done
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    push_staged_image, stage_fs, meta, authfile, Path(tempfile.mkdtemp(prefix="push-", dir=BUILD_ROOT))
                ): meta
                for meta in group
            }
            for future in concurrent.futures.as_completed(futures):
                _meta = futures[future]
                digest = future.result()
                put_json(stage_fs, {"tag": _meta["tag"], "digest": digest}, f"{STAGE}/pushed/{_meta['tag']}.json", BUILD_ROOT)
                done += 1
                if done % 200 == 0:
                    log.info("pushed %d/%d images", done, len(metas))

    run(complete, max(1, min(4, concurrency)))
    run(layers, concurrency)
    return {"pushed": len(metas), "repo": IMAGE_REPO}


def analyze_paths(fs: Any, workdir: Path, only: str) -> dict[str, Any]:
    """Find agentic rows whose staged files do not sit where their own Dockerfile copies from."""
    pool = read_parquet(fs, POOL)
    wanted = set(only.split(",")) if only else None
    columns = {name: pool.column(name).to_pylist() for name in ("SOURCE", "POOL_TASK_KEY", "ENVIRONMENT", "ENVIRONMENT_FILES")}
    report: dict[str, Any] = {"rows": 0, "by_source": {}, "examples": {}, "fixable_by_strip": {},
                              "unfixable": {}, "unfixable_examples": []}
    for source, key, environment, files_value in zip(
        columns["SOURCE"], columns["POOL_TASK_KEY"], columns["ENVIRONMENT"], columns["ENVIRONMENT_FILES"], strict=True
    ):
        if wanted is not None and source not in wanted:
            continue
        staged = inline_map(files_value)
        if staged is None:
            continue
        document = declared_environment(environment)
        dockerfile = str(document.get("dockerfile") or "") if document.get("type") != "image" else ""
        if not dockerfile:
            continue
        report["rows"] += 1
        rules = copy_rules(dockerfile)
        keys = sorted(staged)
        missing, missing_after, prefix = required_sources(rules, keys)
        if not missing:
            continue
        report["by_source"][source] = report["by_source"].get(source, 0) + 1
        report["examples"].setdefault(source, [])
        if len(report["examples"][source]) < 3:
            report["examples"][source].append(
                {
                    "pool_task_key": key,
                    "missing": missing[:6],
                    "missing_after_strip": missing_after[:6],
                    "keys": keys[:10],
                    "copy_sources": [item for item, _ in rules][:6],
                    "strip": prefix,
                }
            )
        if not missing_after:
            report["fixable_by_strip"][source] = report["fixable_by_strip"].get(source, 0) + 1
        else:
            report["unfixable"][source] = report["unfixable"].get(source, 0) + 1
            report["unfixable_examples"].append(
                {
                    "pool_task_key": key,
                    "missing_as_staged": missing[:8],
                    "still_missing": missing_after[:8],
                    "keys": keys[:20],
                    "copy_sources": [item for item, _ in rules][:8],
                }
            )
    put_json(fs, report, f"{PREFIX}/env_repair/staged_paths.json", workdir)
    return report


def apply(fs: Any, workdir: Path, revision: str, digests_path: str) -> dict[str, Any]:
    """Publish the image-repaired pool revision on top of v3 and point the shard artifacts at it."""
    digests = json.loads(read_text(fs, digests_path))
    pool = read_parquet(fs, POOL_V3)
    names = pool.column_names
    columns = {name: pool.column(name).to_pylist() for name in names}
    tags = {
        SOURCE_SQLITE: None,
        SOURCE_PG: None,
        SOURCE_PROGRAMGYM: "programgym",
        SOURCE_DATAWORLD: "dataworld",
        SOURCE_WEBUNIVERSE: "webuniverse",
        SOURCE_AUTOMATION: "automation",
        SOURCE_OFFICERL: "officerl",
    }
    unfixable = {
        entry["pool_task_key"]
        for entries in digests.get("unfixable", {}).values()
        for entry in entries
    }
    over_disk = {
        entry.get("keys", {}).get(tag, "")
        for entry in digests.get("sources", {}).values()
        for tag, size in entry.get("disk_bytes", {}).items()
        if size > DISK_CAP_BYTES
    }
    unfixable |= over_disk
    unfixable_reasons: dict[str, str] = {}
    for entries in digests.get("unfixable", {}).values():
        for entry in entries:
            unfixable_reasons[entry["pool_task_key"]] = str(entry.get("reason", ""))
    for key in over_disk:
        unfixable_reasons[key] = "over_disk_cap: the task assets plus its base image exceed the 10 GB sandbox disk"
    environments: list[str] = []
    files: list[str] = []
    changed = collections.Counter()
    skipped = collections.Counter()
    for source, environment, environment_files, key in zip(
        columns["SOURCE"], columns["ENVIRONMENT"], columns["ENVIRONMENT_FILES"], columns["POOL_TASK_KEY"], strict=True
    ):
        tag_prefix = tags.get(source)
        digest = None
        if not (environment_files or "").strip() or inline_map(environment_files) is not None:
            # v3 already repaired this row's staged map or cleared its dead reference.
            environments.append(environment)
            files.append(environment_files)
            continue
        if source in (SOURCE_SQLITE, SOURCE_PG):
            root = parse_reference(environment_files).path.rstrip("/") + "/"
            digest = digests["shared"].get(source, {}).get(root)
        elif tag_prefix is not None and key not in unfixable:
            digest = digests["sources"].get(source, {}).get("images", {}).get(tag_for(tag_prefix, key))
        if digest is None:
            environments.append(environment)
            files.append(environment_files)
            skipped[source] += 1
            continue
        document = declared_environment(environment)
        rebuilt: dict[str, Any] = {
            "type": "image",
            "image": f"{IMAGE_REPO}@{digest}",
            "pullable_from_daytona_data": True,
            "notes": f"env-repair image built from {source} task assets",
        }
        for name in ("cpus", "memory_mb", "storage_mb"):
            if document.get(name) is not None:
                rebuilt[name] = document[name]
        environments.append(json.dumps(rebuilt, ensure_ascii=False))
        files.append("")
        changed[source] += 1
    new_table = pool.set_column(names.index("ENVIRONMENT"), "ENVIRONMENT", pa.array(environments, type=pa.string()))
    new_table = new_table.set_column(
        names.index("ENVIRONMENT_FILES"), "ENVIRONMENT_FILES", pa.array(files, type=pa.string())
    )
    if new_table.column("POOL_TASK_KEY").to_pylist() != columns["POOL_TASK_KEY"]:
        raise ValueError("POOL_TASK_KEY changed while repairing environments")
    local = workdir / "seed_tasks.filtered.v4.parquet"
    pq.write_table(new_table, local, compression="zstd", row_group_size=10_000)
    pool_revision = _file_sha256(local)
    put_file(fs, local, POOL_V4)
    log.info("Wrote %s (%d rows, sha256 %s)", POOL_V4, new_table.num_rows, pool_revision)

    if not fs.exists(f"{PREFIX}/env_repair/v3_report.json") and fs.exists(REPORT):
        local_report = workdir / "v3_report.json"
        fs.get_file(REPORT, str(local_report))
        put_file(fs, local_report, f"{PREFIX}/env_repair/v3_report.json")
    for path in (SHARDS, ASSIGNMENTS, MANIFEST, AUDIT, README):
        backup(fs, path, workdir)
    backup(fs, POOL_V3, workdir)
    key_source = dict(zip(columns["POOL_TASK_KEY"], columns["SOURCE"], strict=True))
    unfixable_counts = collections.Counter(key_source[key] for key in unfixable)
    syntax: dict[str, Any] = {
        "env_repair": {
            "pool": POOL_V4,
            "pool_revision": pool_revision,
            "image_repo": IMAGE_REPO,
            "code_revision": revision,
            "per_source": {source: changed[source] for source in sorted(changed)},
            "skipped": {source: skipped[source] for source in sorted(skipped)},
            "unfixable": dict(unfixable_counts),
            "unfixable_keys": sorted(unfixable),
            "unfixable_reasons": {key: unfixable_reasons[key] for key in sorted(unfixable_reasons)},
            "webuniverse_modes": dict(
                collections.Counter(digests.get("sources", {}).get(SOURCE_WEBUNIVERSE, {}).get("modes", {}).values())
            ),
            "disk_cap_bytes": DISK_CAP_BYTES,
        }
    }
    syntax["shards"] = rewrite_shards(fs, POOL_V4, pool_revision, workdir)
    syntax["assignments"] = rewrite_assignments(fs, workdir)
    manifest = rewrite_manifest(fs, POOL_V3, pool_revision, syntax, workdir)
    audit = rewrite_audit(fs, pool_revision, syntax, workdir)
    readme = rewrite_readme(fs, pool_revision, syntax, workdir)
    report = {**syntax, "manifest": manifest, "audit": audit, "readme": readme}
    put_json(fs, report, REPORT, workdir)
    return report


KEY_FIX_SOURCES = {
    "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k",
    "TaskTrove:laion__toolscale-v4",
    SOURCE_PROGRAMGYM,
}
DATAWORLD_BASE_BYTES = 5_263_625_530
DATAWORLD_DISK_CAP = 10 * 1024**3


def inline_satisfies(environment: str, staged: dict[str, str]) -> tuple[bool, list[str]]:
    """Whether every path the row's own Dockerfile copies is present in its staged map."""
    document = declared_environment(environment)
    dockerfile = str(document.get("dockerfile") or "")
    if not dockerfile:
        return True, []
    missing = [source for source, _ in copy_rules(dockerfile) if not copy_source_satisfied(source, list(staged))]
    return not missing, missing


def webuniverse_decision(value: str, environment: str) -> dict[str, Any]:
    """Resolve one archive and decide whether its task needs no files, an inline map, or an image."""
    reference = parse_reference(value)
    archive_local = http_fetch(reference.repo, reference.revision, reference.archive, Path(tempfile.gettempdir()))
    with tarfile.open(archive_local, "r:*") as handle:
        names = [member.name for member in handle.getmembers() if member.isfile()]
        declared = reference.subpath.rstrip("/") + "/"
        candidates = sorted(
            {name.rsplit("/environment/", 1)[0] + "/environment/" for name in names if "/environment/" in name}
        )
        root = ""
        resolution = ""
        if any(name.startswith(declared) for name in names):
            root, resolution = declared, "declared"
        elif len(candidates) == 1:
            root, resolution = candidates[0], "corrected"
        if not root:
            return {"mode": "unfixable", "reason": f"no environment directory: layout {names[:6]}"}
        dockerfile = ""
        target = root + "Dockerfile"
        if target in names:
            payload = handle.extractfile(target)
            dockerfile = payload.read().decode("utf-8", errors="replace") if payload else ""
    rules = copy_rules(dockerfile)
    members = webuniverse_members(archive_local, root, rules)
    total = sum(len(data) for _, _, data, _ in members)
    largest = max((len(data) for _, _, data, _ in members), default=0)
    if not members:
        ok, missing = inline_satisfies(environment, {})
        if ok:
            return {"mode": "empty"}
        return {"mode": "unfixable", "reason": f"the recipe copies paths its archive lacks: {missing[:5]}"}
    if largest <= INLINE_FILE_BYTES and total <= INLINE_TASK_BYTES:
        candidate = json.loads(webuniverse_inline_map(archive_local, root))
        ok, missing = inline_satisfies(environment, candidate)
        if ok:
            return {"mode": "inline", "files": json.dumps(candidate, ensure_ascii=False)}
        return {"mode": "unfixable", "reason": f"the recipe copies paths its archive lacks: {missing[:5]}"}
    return {"mode": "image"}


def webuniverse_decisions(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Decide every held WebUniverse row in parallel; the pool rewrite then uses the decisions in order."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futures = {
            pool.submit(webuniverse_decision, row["ENVIRONMENT_FILES"], row["ENVIRONMENT"]): row["ENVIRONMENT_FILES"]
            for row in rows
        }
        decisions: dict[str, dict[str, Any]] = {}
        for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
            decisions[futures[future]] = future.result()
            if done % 500 == 0:
                log.info("decided %d/%d WebUniverse rows", done, len(rows))
    return decisions


def apply_inline(fs: Any, workdir: Path, revision: str) -> dict[str, Any]:
    """Publish pool v3: staged files moved under the paths their Dockerfile copies, plus the no-image WebUniverse rows."""
    pool = read_parquet(fs, POOL)
    names = pool.column_names
    columns = {name: pool.column(name).to_pylist() for name in names}
    held = set(read_parquet(fs, UNRESOLVED).column("pool_task_key").to_pylist())
    webuniverse_rows = [
        {name: columns[name][index] for name in columns}
        for index, source in enumerate(columns["SOURCE"])
        if source == SOURCE_WEBUNIVERSE
    ]
    decisions = webuniverse_decisions(webuniverse_rows)
    environments: list[str] = []
    files: list[str] = []
    changed = collections.Counter()
    staged_fix = collections.Counter()
    webuniverse_modes = collections.Counter()
    still_held = collections.Counter()
    unfixable: dict[str, str] = {}
    for source, key, environment, files_value in zip(
        columns["SOURCE"], columns["POOL_TASK_KEY"], columns["ENVIRONMENT"], columns["ENVIRONMENT_FILES"], strict=True
    ):
        new_files = files_value
        if source in KEY_FIX_SOURCES:
            staged = inline_map(files_value)
            if staged is not None:
                missing, remaining, prefix = required_sources(copy_rules(declared_environment(environment).get("dockerfile") or ""), sorted(staged))
                if missing and not remaining and prefix:
                    staged = {strip_leading([name], prefix)[0]: value for name, value in staged.items()}
                    new_files = json.dumps(staged, ensure_ascii=False)
                elif missing:
                    unfixable[key] = f"staged paths cannot be repaired by stripping: missing {missing[:5]}"
        elif source == SOURCE_WEBUNIVERSE:
            decision = decisions.get(files_value, {"mode": "unfixable", "reason": "no decision"})
            if decision["mode"] == "empty":
                new_files = ""
                webuniverse_modes["empty"] += 1
            elif decision["mode"] == "inline":
                new_files = decision["files"]
                webuniverse_modes["inline"] += 1
            elif decision["mode"] == "image":
                webuniverse_modes["images_pending"] += 1
            else:
                unfixable[key] = str(decision.get("reason", "unfixable"))
        if new_files != files_value:
            changed[source] += 1
            if source in KEY_FIX_SOURCES:
                staged_fix[source] += 1
        elif key in held and source != SOURCE_WEBUNIVERSE:
            still_held[source] += 1
        environments.append(environment)
        files.append(new_files)
    for key in (
        "zhanli_li_dataworld_train_2k_part1:dataworld-p000360-cause-3",
        "zhanli_li_dataworld_train_2k_part1:dataworld-p000360-consequence-3",
    ):
        if key in held:
            unfixable[key] = (
                "over_disk_cap: 5.9 GB of task assets plus the 5.3 GB seedtasks-dataworld base image "
                "exceed the 10 GiB sandbox disk"
            )
            still_held["Zhanli-Li/DataWorld-Train-2k-part1"] -= 1
    new_table = pool.set_column(names.index("ENVIRONMENT"), "ENVIRONMENT", pa.array(environments, type=pa.string()))
    new_table = new_table.set_column(names.index("ENVIRONMENT_FILES"), "ENVIRONMENT_FILES", pa.array(files, type=pa.string()))
    if new_table.column("POOL_TASK_KEY").to_pylist() != columns["POOL_TASK_KEY"]:
        raise ValueError("POOL_TASK_KEY changed while repairing staged paths")
    local = workdir / "seed_tasks.filtered.v4.parquet"
    pq.write_table(new_table, local, compression="zstd", row_group_size=10_000)
    pool_revision = _file_sha256(local)
    put_file(fs, local, POOL_V4)
    log.info("Wrote %s (%d rows, sha256 %s)", POOL_V4, new_table.num_rows, pool_revision)

    if not fs.exists(f"{PREFIX}/env_repair/v3_report.json") and fs.exists(REPORT):
        local_report = workdir / "v3_report.json"
        fs.get_file(REPORT, str(local_report))
        put_file(fs, local_report, f"{PREFIX}/env_repair/v3_report.json")
    for path in (SHARDS, ASSIGNMENTS, MANIFEST, AUDIT, README):
        backup(fs, path, workdir)
    backup(fs, POOL_V3, workdir)
    syntax: dict[str, Any] = {
        "env_repair_inline": {
            "pool": POOL_V3,
            "pool_revision": pool_revision,
            "code_revision": revision,
            "staged_path_fix": dict(staged_fix),
            "webuniverse": dict(webuniverse_modes),
            "still_held_for_images": dict(still_held),
            "unfixable": unfixable,
            "per_source_changed": dict(changed),
        }
    }
    syntax["shards"] = rewrite_shards(fs, POOL_V4, pool_revision, workdir)
    syntax["assignments"] = rewrite_assignments(fs, workdir)
    manifest = rewrite_manifest(fs, POOL_V3, pool_revision, syntax, workdir)
    audit = rewrite_audit(fs, pool_revision, syntax, workdir)
    readme = rewrite_readme_inline(fs, pool_revision, syntax, workdir)
    report = {**syntax, "manifest": manifest, "audit": audit, "readme": readme}
    put_json(fs, report, REPORT, workdir)
    return {**syntax["env_repair_inline"], "rows": new_table.num_rows}


def rewrite_readme_inline(fs: Any, pool_revision: str, syntax: dict[str, Any], workdir: Path) -> dict[str, Any]:
    text = read_text(fs, README)
    repair = syntax["env_repair_inline"]
    staged = repair["staged_path_fix"]
    modes = repair["webuniverse"]
    held = repair["still_held_for_images"]
    unfixable = repair["unfixable"]
    total_fix = sum(staged.values())
    section = (
        f"{total_fix:,} agentic rows staged their setup files one directory too deep: the inlining pass\n"
        "kept the Hugging Face layout (`environment/task_file/...`) while the task's own Dockerfile copies\n"
        "from the build-context root (`COPY task_file/ ...`). The keys were rewritten so every `COPY`\n"
        "source resolves against the context each Dockerfile assumes. No row's environment, task text or\n"
        "declared resources changed.\n\n"
        "| source | rows with staged paths repaired |\n| --- | ---: |\n"
        + "\n".join(f"| `{source}` | {count:,} |" for source, count in sorted(staged.items()))
        + "\n\nFor `WebUniverse-NSL/WebUniverse-Env (fuzzed)`, whose reference is an archive rather than a\n"
        f"staged map, {modes.get('empty', 0):,} rows whose archive carries no setup files had the dead\n"
        f"reference cleared, and {modes.get('inline', 0):,} rows whose files fit the inline budget carry them\n"
        f"with context-relative keys. {modes.get('images_pending', 0):,} WebUniverse rows and\n"
        f"{sum(held.values()):,} other rows are still held for the digest-pinned images that need registry\n"
        "write access; they keep their reference unchanged.\n"
        f"{len(unfixable):,} rows are recorded unfixable. `zhanli_li_dataworld_train_2k_part1:dataworld-p000360-cause-3`\n"
        "and `...:dataworld-p000360-consequence-3` share a 5.9 GB asset set, and with the 5.3 GB\n"
        "`seedtasks-dataworld` base image they need 11.2 GB, above the 10 GB sandbox disk cap.\n"
    )
    text = replace_markdown_section(text, "Staged setup paths", section, "Setup files")
    local = workdir / "README.md"
    local.write_text(text, encoding="utf-8")
    put_file(fs, local, README)
    return {"sha256": _file_sha256(local)}


def verify_inline(fs: Any, workdir: Path) -> dict[str, Any]:
    """Prove pool v3 keeps every pool-filter identity and repairs only staged paths and the no-image WebUniverse rows."""
    report = json.loads(read_text(fs, REPORT))["env_repair_inline"]
    pool_revision = report["pool_revision"]
    old_pool = read_parquet(fs, f"{BACKUP}/seed_tasks.filtered.v2.parquet")
    new_pool = read_parquet(fs, POOL_V3)
    if old_pool.num_rows != new_pool.num_rows:
        raise ValueError("The repaired pool changes the row count")
    for column in ("POOL_TASK_KEY", "TASK_ID"):
        if old_pool.column(column).to_pylist() != new_pool.column(column).to_pylist():
            raise ValueError(f"The repaired pool changes {column} or its order")
    local = workdir / "seed_tasks.filtered.v4.parquet"
    fs.get_file(POOL_V4, str(local))
    if _file_sha256(local) != pool_revision:
        raise ValueError("The published pool sha256 does not match the recorded pool_revision")
    old_env = old_pool.column("ENVIRONMENT").to_pylist()
    old_files = old_pool.column("ENVIRONMENT_FILES").to_pylist()
    new_env = new_pool.column("ENVIRONMENT").to_pylist()
    new_files = new_pool.column("ENVIRONMENT_FILES").to_pylist()
    sources = new_pool.column("SOURCE").to_pylist()
    keys = new_pool.column("POOL_TASK_KEY").to_pylist()
    changed = collections.Counter()
    for index, key in enumerate(keys):
        if old_env[index] != new_env[index]:
            raise ValueError(f"A repaired row changed its environment: {key}")
        if old_files[index] == new_files[index]:
            continue
        changed[sources[index]] += 1
        if key in report["unfixable"]:
            raise ValueError(f"An unfixable row changed: {key}")
        if sources[index] in KEY_FIX_SOURCES:
            staged = inline_map(new_files[index])
            if staged is None:
                raise ValueError(f"A staged-path repair is not an inline map: {key}")
            ok, missing = inline_satisfies(new_env[index], staged)
            if not ok:
                raise ValueError(f"A staged-path repair still misses {missing}: {key}")
        elif sources[index] == SOURCE_WEBUNIVERSE:
            if new_files[index] == "":
                continue
            staged = inline_map(new_files[index])
            if staged is None:
                raise ValueError(f"A WebUniverse inline repair is not a map: {key}")
            ok, missing = inline_satisfies(new_env[index], staged)
            if not ok:
                raise ValueError(f"A WebUniverse inline repair still misses {missing}: {key}")
        else:
            raise ValueError(f"An unexpected row changed: {sources[index]}: {key}")
    if dict(changed) != report["per_source_changed"]:
        raise ValueError(f"The pool changes {dict(changed)} rows but the report counts {report['per_source_changed']}")
    held = set(read_parquet(fs, UNRESOLVED).column("pool_task_key").to_pylist())
    unresolved = set(report["unfixable"])
    changed_keys = {keys[index] for index in range(len(keys)) if old_files[index] != new_files[index]}
    leftover = held - changed_keys - unresolved
    waiting = sum(report["still_held_for_images"].values()) + report["webuniverse"].get("images_pending", 0)
    if len(leftover) != waiting:
        raise ValueError(f"{len(leftover)} held rows still carry external references but the report says {waiting}")
    shards = read_parquet(fs, SHARDS)
    old_shards = read_parquet(fs, f"{BACKUP}/shards.parquet")
    columns = {name: shards.column(name).to_pylist() for name in shards.column_names}
    before = {name: old_shards.column(name).to_pylist() for name in old_shards.column_names}
    for name in ("shard_id", "n_tasks", "task_keys_sha256", "source", "teacher", "agentic", "harness"):
        if columns[name] != before[name]:
            raise ValueError(f"The shard table changes {name}")
    if set(columns["pool"]) != {POOL_V3} or set(columns["pool_revision"]) != {pool_revision}:
        raise ValueError("A shard row does not point at the repaired pool")
    assignments = read_parquet(fs, ASSIGNMENTS)
    old_assignments = read_parquet(fs, f"{BACKUP}/assignments.parquet")
    triple = list(zip(assignments.column("pool_task_key").to_pylist(), assignments.column("teacher").to_pylist(), assignments.column("shard_id").to_pylist(), strict=True))
    old_triple = list(zip(old_assignments.column("pool_task_key").to_pylist(), old_assignments.column("teacher").to_pylist(), old_assignments.column("shard_id").to_pylist(), strict=True))
    if triple != old_triple:
        raise ValueError("The assignment table changes a (task, teacher, shard) triple")
    return {
        "pool_rows": new_pool.num_rows,
        "pool_revision": pool_revision,
        "changed_rows": dict(changed),
        "unfixable_rows": len(unresolved),
        "waiting_for_images": sum(report["still_held_for_images"].values()) + report["webuniverse"].get("images_pending", 0),
        "shards": shards.num_rows,
        "assignments": assignments.num_rows,
        "assignment_digest": content_sha256("\n".join(f"{key}|{teacher}|{shard}" for key, teacher, shard in triple).encode()),
    }


def verify(fs: Any, workdir: Path) -> dict[str, Any]:
    """Prove the repaired pool keeps every pool-filter identity and only held rows changed."""
    report = json.loads(read_text(fs, REPORT))
    pool_revision = report["env_repair"]["pool_revision"]
    old_pool = read_parquet(fs, f"{BACKUP}/seed_tasks.filtered.v3.parquet")
    new_pool = read_parquet(fs, POOL_V4)
    if old_pool.num_rows != new_pool.num_rows:
        raise ValueError(f"The repaired pool changes the row count: {old_pool.num_rows} -> {new_pool.num_rows}")
    for column in ("POOL_TASK_KEY", "TASK_ID"):
        if old_pool.column(column).to_pylist() != new_pool.column(column).to_pylist():
            raise ValueError(f"The repaired pool changes a {column} value or its order")
    local = workdir / "seed_tasks.filtered.v4.parquet"
    fs.get_file(POOL_V4, str(local))
    if _file_sha256(local) != pool_revision:
        raise ValueError("The published pool sha256 does not match the recorded pool_revision")
    unfixable = set(report["env_repair"].get("unfixable_keys", []))
    held = set(read_parquet(fs, UNRESOLVED).column("pool_task_key").to_pylist())
    old_environments = old_pool.column("ENVIRONMENT").to_pylist()
    old_files = old_pool.column("ENVIRONMENT_FILES").to_pylist()
    new_environments = new_pool.column("ENVIRONMENT").to_pylist()
    new_files = new_pool.column("ENVIRONMENT_FILES").to_pylist()
    keys = new_pool.column("POOL_TASK_KEY").to_pylist()
    sources = new_pool.column("SOURCE").to_pylist()
    fixed = collections.Counter()
    for index, key in enumerate(keys):
        if (old_environments[index], old_files[index]) == (new_environments[index], new_files[index]):
            continue
        if key in unfixable:
            raise ValueError(f"An unfixable row changed: {key}")
        if new_environments[index] == old_environments[index]:
            # A WebUniverse task whose context is empty or small keeps its own recipe and either
            # clears the reference or carries an inline map of its build context.
            if new_files[index]:
                payload = json.loads(new_files[index])
                if not isinstance(payload, dict) or not all(isinstance(value, str) for value in payload.values()):
                    raise ValueError(f"A repaired row carries a non-object setup map: {key}")
            continue
        document = json.loads(new_environments[index])
        image = str(document.get("image") or "")
        if document.get("type") != "image" or "@sha256:" not in image or not image.startswith(IMAGE_REPO):
            raise ValueError(f"A repaired row is not a digest-pinned image: {key}: {image}")
        if new_files[index] != "":
            raise ValueError(f"A repaired row still carries setup files: {key}")
        fixed[sources[index]] += 1
    inlined = report["env_repair"]["per_source"]
    if dict(fixed) != inlined:
        raise ValueError(f"The repaired pool changes {dict(fixed)} rows but the report counts {inlined}")
    leftover = {
        key
        for index, key in enumerate(keys)
        if key in held
        and key not in unfixable
        and inline_map(new_files[index]) is None
        and new_files[index] != ""
    }
    if leftover:
        raise ValueError(f"{len(leftover)} held rows still carry an external reference after v4")
    removed = unfixable - held
    if removed:
        raise ValueError(f"{len(removed)} rows are marked unfixable but are not held rows")

    shards = read_parquet(fs, SHARDS)
    old_shards = read_parquet(fs, f"{BACKUP}/shards.parquet")
    columns = {name: shards.column(name).to_pylist() for name in shards.column_names}
    before = {name: old_shards.column(name).to_pylist() for name in old_shards.column_names}
    for name in ("shard_id", "n_tasks", "task_keys_sha256", "source", "teacher", "agentic", "harness"):
        if columns[name] != before[name]:
            raise ValueError(f"The shard table changes {name}")
    if set(columns["pool"]) != {POOL_V4} or set(columns["pool_revision"]) != {pool_revision}:
        raise ValueError("A shard row does not point at the repaired pool")
    assignments = read_parquet(fs, ASSIGNMENTS)
    old_assignments = read_parquet(fs, f"{PREFIX}/env_repair/backup/assignments.parquet")
    triple = list(
        zip(
            assignments.column("pool_task_key").to_pylist(),
            assignments.column("teacher").to_pylist(),
            assignments.column("shard_id").to_pylist(),
            strict=True,
        )
    )
    old_triple = list(
        zip(
            old_assignments.column("pool_task_key").to_pylist(),
            old_assignments.column("teacher").to_pylist(),
            old_assignments.column("shard_id").to_pylist(),
            strict=True,
        )
    )
    if triple != old_triple:
        raise ValueError("The assignment table changes a (task, teacher, shard) triple")
    return {
        "pool_rows": new_pool.num_rows,
        "pool_revision": pool_revision,
        "fixed_rows": dict(fixed),
        "unfixable_rows": len(unfixable),
        "shards": shards.num_rows,
        "assignments": assignments.num_rows,
        "assignment_digest": content_sha256(
            "\n".join(f"{key}|{teacher}|{shard}" for key, teacher, shard in triple).encode()
        ),
    }


def relax_apt_pins(instructions: list[str]) -> list[str]:
    """Drop exact package versions the Debian/Ubuntu archive no longer serves, keeping the package set."""
    relaxed: list[str] = []
    for instruction in instructions:
        head, _, rest = instruction.partition(" ")
        if head.upper() == "RUN" and ("apt-get install" in rest or "apt install" in rest):
            rest = re.sub(r"(?<![\w.-])([A-Za-z0-9][A-Za-z0-9+.-]*)=[0-9][^\s]*", r"\1", rest)
            instruction = f"{head} {rest}"
        relaxed.append(instruction)
    return relaxed


def from_reference(instructions: list[str]) -> str:
    for instruction in instructions:
        if instruction.upper().startswith("FROM "):
            return instruction.split(None, 1)[1].strip()
    raise ValueError("A recipe has no FROM instruction")


def build_variant_bases(
    variants: dict[str, list[str]],
    prefix: str,
    authfile: Path,
    context: dict[str, Path],
    after: str,
    stage_fs: Any | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """One base image per distinct set of shared build steps, so per-task images add only their files."""
    images: dict[str, str] = {}
    failures: dict[str, str] = {}
    for sha, instructions in sorted(variants.items()):
        tag = f"{prefix}-base-{sha[:10]}"
        if stage_fs is not None:
            existing = staged_meta(stage_fs, tag)
            if existing is not None:
                reference = f"{IMAGE_REPO}@{existing['manifest']['digest']}"
                cache = BUILD_ROOT / "bases" / slug(reference)
                materialize_layout(stage_fs, existing, cache)
                images[sha] = reference
                log.info("reusing staged base %s", tag)
                continue

        if prefix == "programgym":
            instructions = relax_apt_pins(instructions)
            # The xpack GCC bundle keeps libiconv in libexec and its symlinked launcher loses the
            # relative path; the runtime needs the directory on the loader path.
            if instructions and instructions[0].upper().startswith("FROM"):
                instructions = [
                    instructions[0],
                    "ENV LD_LIBRARY_PATH=/opt/gcc-13/libexec",
                    *instructions[1:],
                ]

        def mutate(rootfs: Path, instructions: list[str] = instructions) -> None:
            run_dockerfile_prefix(rootfs, instructions, context, authfile)
            if after:
                chroot_exec(rootfs, after, {"PATH": DEFAULT_PATH, "DEBIAN_FRONTEND": "noninteractive", "HOME": "/root"})

        try:
            digest = mutate_image(tag, from_reference(instructions), authfile, mutate, [], stage_fs=stage_fs)
            images[sha] = digest if digest.startswith(IMAGE_REPO) else f"{IMAGE_REPO}@{digest}"
            log.info("built variant base %s -> %s", tag, images[sha])
        except Exception as error:
            failures[sha] = str(error)[:600]
            log.error("variant base %s failed: %s", tag, error)
    return images, failures


def build(
    fs: Any,
    workdir: Path,
    only: str,
    limit: int,
    concurrency: int,
    digests_path: str,
    stage: bool = False,
    stage_store: Any | None = None,
) -> dict[str, Any]:
    """Build the digest-pinned image every held row will reference."""
    held, _ = held_rows(fs)
    columns = {name: held.column(name).to_pylist() for name in held.column_names}
    rows_by_source: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for index, source in enumerate(columns["SOURCE"]):
        rows_by_source[source].append({name: columns[name][index] for name in columns})
    wanted = set(only.split(",")) if only else set(rows_by_source)
    if limit:
        for source in rows_by_source:
            rows_by_source[source] = rows_by_source[source][:limit]
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    authfile = hf_authfile(BUILD_ROOT)
    api = HfApi(token=token())
    tree_cache: dict[tuple[str, str], list[Any]] = {}
    text_cache: dict[str, str] = {}
    source_plans: list[SourcePlan] = []
    results: dict[str, Any] = {
        "sources": {},
        "shared": {},
        "unfixable": {},
        "bases": {},
        "base_unpacked_bytes": {},
        "staged": stage,
    }
    stage_fs = stage_store if stage else None
    if stage and stage_fs is None:
        raise ValueError("Staging needs a stage store")
    base_meta: dict[str, dict[str, str]] = {}

    for source, prefix, base, setup in (
        (
            SOURCE_SQLITE,
            "sixgym-sqlite",
            "python:3.12-slim",
            "apt-get update -qq && apt-get install -y -qq --no-install-recommends sqlite3 && rm -rf /var/lib/apt/lists/*",
        ),
        (
            SOURCE_PG,
            "sixgym-pg",
            "postgres:16",
            "apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-pip "
            "&& rm -rf /var/lib/apt/lists/*",
        ),
    ):
        if source not in wanted:
            continue
        images: dict[str, str] = {}
        for (repo, revision, root), files in plan_database_images(rows_by_source[source], api, tree_cache).items():
            tag = f"{prefix}-{slug(root.strip('/'))}"
            images[root] = (
                "sha256:dry-" + content_sha256(tag.encode())
                if DRY_RUN
                else build_shared_image(tag, base, setup, files, authfile, "/workspace", stage_fs=stage_fs)
            )
        results["shared"][source] = images

    if SOURCE_DATAWORLD in wanted:
        source_plans.append(plan_hf_dir_source(SOURCE_DATAWORLD, "dataworld", rows_by_source[SOURCE_DATAWORLD], api, tree_cache))

    if SOURCE_AUTOMATION in wanted:
        source_plans.append(plan_hf_dir_source(SOURCE_AUTOMATION, "automation", rows_by_source[SOURCE_AUTOMATION], api, tree_cache))

    if SOURCE_OFFICERL in wanted:
        source_plans.append(plan_officerl(rows_by_source[SOURCE_OFFICERL]))

    if SOURCE_PROGRAMGYM in wanted:
        tasks, variants = collect_programgym(rows_by_source[SOURCE_PROGRAMGYM], api, tree_cache, text_cache)
        if variants:
            first = tasks[0]
            go_archive = hf_hub_download(
                first["repo"],
                f"{first['task_dir']}/environment/programgym-go.tar.gz",
                repo_type="dataset",
                revision=first["revision"],
                token=token(),
            )
            if DRY_RUN:
                variant_images, variant_failures = {sha: "sha256:dry-" + sha for sha in variants}, {}
            else:
                variant_images, variant_failures = build_variant_bases(
                    variants,
                    "programgym",
                    authfile,
                    {"programgym-go.tar.gz": Path(go_archive)},
                    "id -u agent >/dev/null 2>&1 || useradd -m -s /bin/bash agent; mkdir -p /home/agent /workspace; "
                    "chown -R agent:agent /home/agent /workspace",
                    stage_fs=stage_fs,
                )
                base_meta.update(
                    {
                        reference: {"kind": "staged", "tag": f"programgym-base-{sha[:10]}"}
                        for sha, reference in variant_images.items()
                    }
                )
            results["bases"].update({f"programgym:{sha}": digest for sha, digest in variant_images.items()})
            for task in tasks:
                if task["variant"] not in variant_images:
                    results["unfixable"].setdefault(SOURCE_PROGRAMGYM, []).append(
                        {
                            "pool_task_key": task["pool_task_key"],
                            "reason": f"toolchain base failed: {variant_failures.get(task['variant'], '')[:400]}",
                        }
                    )
            source_plans.append(plan_programgym(tasks, variant_images))

    if SOURCE_WEBUNIVERSE in wanted:
        infos, variants, unfixable = collect_webuniverse(rows_by_source[SOURCE_WEBUNIVERSE])
        if DRY_RUN:
            variant_images, variant_failures = {sha: "sha256:dry-" + sha for sha in variants}, {}
        else:
            variant_images, variant_failures = build_variant_bases(
                variants, "webuniverse", authfile, {}, "", stage_fs=stage_fs
            )
        base_meta.update(
            {
                reference: {"kind": "staged", "tag": f"webuniverse-base-{sha[:10]}"}
                for sha, reference in variant_images.items()
            }
        )
        results["bases"].update({f"webuniverse:{sha}": digest for sha, digest in variant_images.items()})
        for info in infos:
            if info["mode"] == "image" and info["variant"] not in variant_images:
                unfixable.append(
                    {
                        "pool_task_key": info["pool_task_key"],
                        "reason": f"toolchain base failed: {variant_failures.get(info['variant'], '')[:400]}",
                    }
                )
        webuniverse = SourcePlan(source=SOURCE_WEBUNIVERSE, unfixable=unfixable)
        webuniverse.jobs = webuniverse_jobs(infos, variant_images)
        source_plans.append(webuniverse)
        results["unfixable"][SOURCE_WEBUNIVERSE] = unfixable
        results["sources"].setdefault(SOURCE_WEBUNIVERSE, {"images": {}})["modes"] = {
            info["pool_task_key"]: info["mode"] for info in infos
        }

    if stage and fs.exists(digests_path):
        previous = json.loads(read_text(fs, digests_path))
        results["base_unpacked_bytes"] = previous.get("base_unpacked_bytes", {})
        for plan in source_plans:
            known = previous.get("sources", {}).get(plan.source, {})
            images = known.get("images", {})
            layer_bytes = known.get("layer_bytes", {})
            disk_bytes = known.get("disk_bytes", {})
            kept = []
            for job in plan.jobs:
                if job.tag in images:
                    plan.shared_image[job.tag] = images[job.tag]
                    entry = results["sources"].setdefault(plan.source, {"images": {}})
                    entry["images"][job.tag] = images[job.tag]
                    if job.tag in layer_bytes:
                        entry.setdefault("layer_bytes", {})[job.tag] = layer_bytes[job.tag]
                    if job.tag in disk_bytes:
                        entry.setdefault("disk_bytes", {})[job.tag] = disk_bytes[job.tag]
                    entry.setdefault("keys", {})[job.tag] = job.pool_task_key
                else:
                    kept.append(job)
            log.info("%s: reusing %d staged images, %d to go", plan.source, len(plan.jobs) - len(kept), len(kept))
            plan.jobs = kept
    execute_jobs(source_plans, authfile, concurrency, results, stage_fs=stage_fs, base_meta=base_meta)
    for entries in results["unfixable"].values():
        seen = set()
        unique = []
        for entry in entries:
            if entry["pool_task_key"] in seen:
                continue
            seen.add(entry["pool_task_key"])
            unique.append(entry)
        entries[:] = unique
    for source_plan in source_plans:
        results["unfixable"].setdefault(source_plan.source, []).extend(source_plan.unfixable)
        results["sources"].setdefault(source_plan.source, {"images": {}}).setdefault("notes", source_plan.notes)
    results["pool"] = POOL
    results["image_repo"] = IMAGE_REPO
    put_json(fs, results, digests_path, workdir)
    log.info("BUILD_DONE %s", json.dumps({source: len(value["images"]) for source, value in results["sources"].items()}))
    return results


def build_shared_image(
    tag: str,
    base: str,
    setup: str,
    files: list[tuple[str, SourceFile, int]],
    authfile: Path,
    workdir: str,
    stage_fs: Any | None = None,
) -> str:
    """One image that carries a whole source's shared asset set."""
    if stage_fs is not None:
        existing = staged_meta(stage_fs, tag)
        if existing is not None:
            log.info("reusing staged image %s", tag)
            return existing["manifest"]["digest"]
    work = Path(tempfile.mkdtemp(prefix="shared-", dir=BUILD_ROOT))
    try:
        copies: list[tuple[str, Path, int]] = []
        for destination, source, mode in files:
            copies.append((destination, fetch_source(source, work), mode))

        def mutate(rootfs: Path) -> None:
            chroot_exec(
                rootfs,
                setup,
                {"PATH": DEFAULT_PATH, "DEBIAN_FRONTEND": "noninteractive", "HOME": "/root"},
            )

        digest = mutate_image(tag, base, authfile, mutate, copies, stage_fs=stage_fs)
        return digest
    finally:
        shutil.rmtree(work, ignore_errors=True)




def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=(
            MODE_INSPECT,
            MODE_MEASURE,
            MODE_PROBE,
            MODE_BUILD,
            MODE_STAGE,
            MODE_PUSH,
            MODE_PATHS,
            MODE_APPLY,
            MODE_VERIFY,
            MODE_APPLY_INLINE,
            MODE_VERIFY_INLINE,
        ),
        required=True,
    )
    parser.add_argument("--revision", default="")
    parser.add_argument("--only", default="", help="comma-separated source names for a pilot run")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--digests", default=DIGESTS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    global DRY_RUN
    DRY_RUN = args.dry_run
    log.info("env_repair %s revision=%s dry_run=%s", args.mode, args.revision, DRY_RUN)
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    for name in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(name).setLevel(logging.WARNING)
    fs, _ = filesystem_for(PREFIX)
    stage_store, _ = filesystem_for(STAGE)
    with tempfile.TemporaryDirectory(prefix="env_repair_") as workdir_text:
        workdir = Path(workdir_text)
        if args.mode == MODE_INSPECT:
            inspect(fs, workdir)
            return
        if args.mode == MODE_PROBE:
            probe(fs, workdir, args.only)
            return
        if args.mode == MODE_PATHS:
            log.info(
                "PATHS_DONE %s", json.dumps(analyze_paths(fs, workdir, args.only), sort_keys=True)[:4000]
            )
            return
        if args.mode == MODE_APPLY_INLINE:
            log.info("APPLY_INLINE_DONE %s", json.dumps(apply_inline(fs, workdir, args.revision), sort_keys=True)[:4000])
            return
        if args.mode == MODE_VERIFY_INLINE:
            log.info("VERIFY_INLINE_OK %s", json.dumps(verify_inline(fs, workdir), sort_keys=True)[:4000])
            return
        if args.mode == MODE_BUILD:
            build(fs, workdir, args.only, args.limit, args.concurrency, args.digests)
            return
        if args.mode == MODE_STAGE:
            build(
                fs,
                workdir,
                args.only,
                args.limit,
                args.concurrency,
                args.digests,
                stage=True,
                stage_store=stage_store,
            )
            return
        if args.mode == MODE_PUSH:
            log.info("PUSH_DONE %s", json.dumps(push_staged(stage_store, args.concurrency), sort_keys=True)[:4000])
            return
        if args.mode == MODE_APPLY:
            log.info(
                "APPLY_DONE %s", json.dumps(apply(fs, workdir, args.revision, args.digests), sort_keys=True)
            )
            return
        if args.mode == MODE_VERIFY:
            log.info("VERIFY_OK %s", json.dumps(verify(fs, workdir), sort_keys=True))
            return
        measure(fs, workdir)


if __name__ == "__main__":
    main()
