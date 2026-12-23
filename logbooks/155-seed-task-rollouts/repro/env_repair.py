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
import concurrent.futures
import dataclasses
import hashlib
import io
import json
import logging
import os
import statistics
import tarfile
import tempfile
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from inline_env_files import classify, parse_reference

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("env_repair")

SLUG = "20261222"
PREFIX = f"s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-{SLUG}"
POOL = f"{PREFIX}/seed_tasks.filtered.v2.parquet"
UNRESOLVED = f"{PREFIX}/env_inline_unresolved.parquet"
MEASURE = f"{PREFIX}/env_repair/measure.json"
INSPECT = f"{PREFIX}/env_repair/inspect.json"
PLAN = f"{PREFIX}/env_repair/plan.json"

MODE_INSPECT = "inspect"
MODE_MEASURE = "measure"
MODE_PROBE = "probe"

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


def token() -> str | None:
    secret = Path("/run/rigging/secrets/HF_TOKEN")
    return secret.read_text(encoding="utf-8").strip() if secret.is_file() else None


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


def probe_webuniverse(value: str) -> dict[str, Any]:
    """Resolve one fuzzed WebUniverse archive to the directory its task actually builds from."""
    reference = parse_reference(value)
    result: dict[str, Any] = {"archive": reference.archive, "declared": reference.subpath}
    path = hf_hub_download(
        reference.repo, reference.archive, repo_type="dataset", revision=reference.revision, token=token()
    )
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


def probe(fs: Any, workdir: Path) -> dict[str, Any]:
    """Plan the fix for every held source: what each task's assets are and how they will be delivered."""
    api = HfApi(token=token())
    held, _ = held_rows(fs)
    columns = {name: held.column(name).to_pylist() for name in ("SOURCE", "TASK_ID", "POOL_TASK_KEY", "ENVIRONMENT_FILES")}
    per_source: dict[str, list[int]] = collections.defaultdict(list)
    for index, source in enumerate(columns["SOURCE"]):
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=(MODE_INSPECT, MODE_MEASURE, MODE_PROBE), required=True)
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
        if args.mode == MODE_PROBE:
            probe(fs, workdir)
            return
        measure(fs, workdir)


if __name__ == "__main__":
    main()
