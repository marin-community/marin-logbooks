#!/usr/bin/env python3
# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inline the pool's external setup files into a new filtered pool revision (marin-logbooks#155).

The rollout driver builds each agentic sandbox from the row's own Dockerfile and
`ENVIRONMENT_FILES`, and accepts only a JSON object of path to content (`base64:`
marks bytes). Some pool rows instead name their build context externally: an HF
dataset directory, a GitHub tarball, or an HF archive plus a subpath. This script
resolves every such reference at its pinned revision, inlines the files under the
caps below, and writes a new filtered pool revision whose `POOL_TASK_KEY` values
and shard ids are unchanged. It then rewrites the shard manifest, the shards and
assignments tables, the audit and the README against that revision.

Runs as an in-region Iris CPU job on cw-rno2a. `--mode survey` classifies the
references and resolves a sample per source without writing the pool.
"""

from __future__ import annotations

import argparse
import base64
import collections
import dataclasses
import hashlib
import json
import logging
import os
import re
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("inline_env_files")

SLUG = "20261222"
PREFIX = f"s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-{SLUG}"
POOL = f"{PREFIX}/seed_tasks.filtered.parquet"
POOL_V2 = f"{PREFIX}/seed_tasks.filtered.v2.parquet"
SHARDS = f"{PREFIX}/shards.parquet"
ASSIGNMENTS = f"{PREFIX}/assignments.parquet"
MANIFEST = f"{PREFIX}/shard_manifest.json"
AUDIT = f"{PREFIX}/pool_audit.json"
README = f"{PREFIX}/README.md"
REPORT = f"{PREFIX}/env_inline_report.json"
UNRESOLVED = f"{PREFIX}/env_inline_unresolved.parquet"

# A build context must stay small: the pool repeats one row's setup files once per
# teacher, so a per-file and per-task cap bounds the parquet without hiding a loss.
MAX_FILE_BYTES = 64_000
MAX_TASK_BYTES = 2_000_000


@dataclasses.dataclass(frozen=True)
class Caps:
    """The inline budget for one source's build context."""

    file_bytes: int
    task_bytes: int


DEFAULT_CAPS = Caps(file_bytes=MAX_FILE_BYTES, task_bytes=MAX_TASK_BYTES)
# A source whose whole context fits a wider budget keeps every file. A context that
# does not fit is never inlined partially: a build context missing one of its files
# would run the task broken and hide the loss, so such a row stays unresolved.
SOURCE_CAPS: dict[str, Caps] = {
    "harness-hub/automation-adapter-envs": Caps(file_bytes=1_000_000, task_bytes=4_000_000),
    "baidu-frontier-research/OfficeRL-500": Caps(file_bytes=16_000_000, task_bytes=32_000_000),
}
# A source whose every task carries a multi-megabyte build context is not inlined at
# any budget a single parquet row per teacher can hold. Its rows keep their own
# reference so a driver fails the shard instead of running a broken task.
EXTERNAL_ONLY: dict[str, str] = {
    "WebUniverse-NSL/WebUniverse-Env (fuzzed)": (
        "every task's build context is the web app the task edits; across 24 sampled archives the "
        "inline-sized files alone are 0.01-1.5 MB per task plus 0.3-10 MB of over-cap assets, and 13 of "
        "the 24 name a subpath that the archive does not contain"
    ),
}
# Directories a task's own Dockerfile never copies into the image; the pool builder
# already dropped them from its archived contexts.
IGNORED_DIRECTORIES = ("solution", "tests", "verifier")
IGNORED_ROOT_FILES = ("instruction.md", "task.yaml", "task.yml", "task.toml")
DOCKERFILE_NAMES = ("dockerfile",)
SAMPLE_REFS_PER_SOURCE = 2
ARCHIVE_SAMPLE_REFS = 24
LAYOUT_SAMPLE_NAMES = 10

MODE_SURVEY = "survey"
MODE_APPLY = "apply"
MODE_VERIFY = "verify"
MODE_REPORT = "report"


@dataclasses.dataclass(frozen=True)
class Reference:
    """One external build context the pool names instead of inlining."""

    kind: str
    raw: str
    repo: str = ""
    revision: str = ""
    path: str = ""
    archive: str = ""
    subpath: str = ""
    url: str = ""


@dataclasses.dataclass
class Resolution:
    """The inline map for one reference, or the reason it cannot be built."""

    files: dict[str, str] = dataclasses.field(default_factory=dict)
    skipped: list[tuple[str, int, str]] = dataclasses.field(default_factory=list)
    error: str = ""
    bytes_inlined: int = 0
    layout: list[str] = dataclasses.field(default_factory=list)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def classify(value: str | None) -> str:
    """One of empty, inline, hf_dir, hf_archive, facet_zip, github_tarball, hf_seed_files, other."""
    text = (value or "").strip()
    if not text:
        return "empty"
    if text.startswith("hf://datasets/"):
        return "hf_dir"
    if text.startswith("http://") or text.startswith("https://"):
        return "github_tarball"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return "other"
    if not isinstance(parsed, dict):
        return "other"
    if "__hf_seed_files__" in parsed:
        return "hf_seed_files"
    if {"hf_repo", "revision"} <= set(parsed) and "archive" in parsed:
        return "hf_archive"
    if {"hf_repo", "revision", "zip_file"} <= set(parsed):
        return "facet_zip"
    if parsed and all(isinstance(item, str) for item in parsed.values()):
        return "inline"
    return "other"


def parse_reference(value: str) -> Reference:
    """Parse a non-inline `ENVIRONMENT_FILES` value into the place its files live."""
    kind = classify(value)
    text = value.strip()
    if kind == "hf_dir":
        spec = text[len("hf://datasets/") :]
        owner, rest = spec.split("/", 1)
        name, rest = rest.split("/", 1) if "/" in rest else (rest, "")
        repo, _, revision = name.partition("@")
        return Reference(kind=kind, raw=text, repo=f"{owner}/{repo}", revision=revision, path=rest)
    if kind == "github_tarball":
        match = re.fullmatch(r"https://codeload\.github\.com/([^/]+/[^/]+)/tar\.gz/([^/]+)", text)
        repo = match.group(1) if match else ""
        return Reference(kind=kind, raw=text, repo=repo, url=text)
    parsed = json.loads(text)
    if kind == "hf_archive":
        return Reference(
            kind=kind,
            raw=text,
            repo=str(parsed["hf_repo"]),
            revision=str(parsed["revision"]),
            archive=str(parsed.get("archive") or ""),
            subpath=str(parsed.get("subpath") or ""),
        )
    if kind == "facet_zip":
        return Reference(
            kind=kind,
            raw=text,
            repo=str(parsed["hf_repo"]),
            revision=str(parsed["revision"]),
            archive=str(parsed.get("zip_file") or ""),
            path=str(parsed.get("archive_path") or ""),
        )
    return Reference(kind=kind, raw=text)


def is_ignored(path: str, root: str) -> bool:
    """Whether a build-context file is metadata the image never needs or must not replace."""
    relative = path[len(root) :].lstrip("/") if root and path.startswith(root) else path
    parts = relative.split("/")
    if any(part.lower() in IGNORED_DIRECTORIES for part in parts[:-1]):
        return True
    name = parts[-1].lower()
    if name in DOCKERFILE_NAMES:
        return True
    return len(parts) == 1 and name in IGNORED_ROOT_FILES


def encode_payload(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return "base64:" + base64.b64encode(raw).decode("ascii")


class FileSource:
    """Fetches the files a reference names, pinned by revision, with per-repo caching."""

    def __init__(self, api: HfApi, token: str | None, workdir: Path) -> None:
        self.api = api
        self.token = token
        self.workdir = workdir
        self._trees: dict[str, list[tuple[str, int]]] = {}
        self._members: dict[str, tuple[Path, str]] = {}
        self._archives: dict[tuple[str, str, str], Path] = {}
        self._seed_files: dict[tuple[str, str, str], dict[tuple[int, str], bytes]] = {}

    def repo_tree(self, repo: str, revision: str) -> list[tuple[str, int]]:
        key = f"{repo}@{revision}"
        if key not in self._trees:
            files = [
                (entry.path, int(entry.size or 0))
                for entry in self.api.list_repo_tree(repo, revision=revision, repo_type="dataset", recursive=True)
                if getattr(entry, "size", None) is not None
            ]
            self._trees[key] = files
            log.info("Listed %s@%s: %d files", repo, revision[:12], len(files))
        return self._trees[key]

    def hf_file(self, repo: str, revision: str, path: str) -> bytes:
        local = hf_hub_download(repo, path, repo_type="dataset", revision=revision, token=self.token)
        return Path(local).read_bytes()

    def archive_path(self, repo: str, revision: str, name: str) -> Path:
        key = (repo, revision, name)
        if key not in self._archives:
            local = hf_hub_download(repo, name, repo_type="dataset", revision=revision, token=self.token)
            self._archives[key] = Path(local)
        return self._archives[key]

    def url_path(self, url: str) -> Path:
        key = sha256_bytes(url.encode())[:16]
        target = self.workdir / f"{key}.tar.gz"
        if not target.exists():
            request = urllib.request.Request(url, headers={"User-Agent": "marin-pool-filter/1.0"})
            with urllib.request.urlopen(request, timeout=300) as response:
                target.write_bytes(response.read())
        return target

    def seed_files(self, repo: str, revision: str, parquet: str) -> dict[tuple[int, str], bytes]:
        """The seed files a pool row's `__hf_seed_files__` pointer names, keyed by row and file name."""
        key = (repo, revision, parquet)
        if key not in self._seed_files:
            local = hf_hub_download(repo, parquet, repo_type="dataset", revision=revision, token=self.token)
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
            self._seed_files[key] = files
            log.info("Loaded %d seed files from %s@%s/%s", len(files), repo, revision[:12], parquet)
        return self._seed_files[key]


def context_files(entries: list[tuple[str, int]], root: str, read: Any, caps: Caps) -> Resolution:
    """Inline the entries under `root` within its budget, keeping paths relative to the root."""
    resolution = Resolution()
    candidates = [
        (path[len(root) :].lstrip("/"), size)
        for path, size in entries
        if path.startswith(root) and not is_ignored(path, root)
    ]
    if not candidates:
        resolution.error = "no files under the reference"
        return resolution
    # Decide from the listing alone: a context that cannot fit is never partly downloaded or partly built.
    over = [(name, size) for name, size in candidates if size > caps.file_bytes]
    if over or sum(size for _, size in candidates) > caps.task_bytes:
        largest = max(over, key=lambda item: item[1]) if over else max(candidates, key=lambda item: item[1])
        reason = "over_file_cap" if over else "over_task_cap"
        resolution.skipped = [(name, size, reason) for name, size in over or candidates][:10]
        resolution.error = (
            f"{len(over) or len(candidates)} of {len(candidates)} files are over the inline budget "
            f"(largest {largest[0]}, {largest[1]} B, {reason}); {len(candidates)} files total"
        )
        return resolution
    total = 0
    for relative, _ in candidates:
        payload = encode_payload(read(f"{root}{relative}"))
        resolution.files[relative] = payload
        total += len(payload)
    resolution.bytes_inlined = total
    return resolution


def resolve_seed_files(source: FileSource, reference: Reference, caps: Caps) -> Resolution:
    """Inline a `__hf_seed_files__` map: its own inline entries plus the files it points at."""
    parsed = json.loads(reference.raw)
    files = {path: content for path, content in parsed.items() if isinstance(content, str)}
    total = sum(len(content) for content in files.values())
    resolution = Resolution(files=files)
    for entry in parsed.get("__hf_seed_files__") or []:
        path = str(entry.get("path") or "")
        if not path.startswith("/"):
            resolution.error = f"a `__hf_seed_files__` entry names a relative path ({path!r})"
            resolution.files = {}
            return resolution
        content = source.seed_files(str(entry["hf_repo"]), str(entry["revision"]), str(entry["parquet"])).get(
            (int(entry["row_idx"]), str(entry["seed_file_name"]))
        )
        if content is None:
            resolution.skipped.append((path, 0, "missing_from_parquet"))
            continue
        if len(content) > caps.file_bytes or total + len(content) > caps.task_bytes:
            resolution.skipped.append((path, len(content), "over_file_cap"))
            continue
        payload = encode_payload(content)
        resolution.files[path] = payload
        total += len(payload)
    if resolution.skipped:
        largest = max(resolution.skipped, key=lambda item: item[1])
        resolution.error = (
            f"{len(resolution.skipped)} seed files are over the inline caps or absent "
            f"(largest {largest[0]}, {largest[1]} B, {largest[2]})"
        )
        resolution.files = {}
    resolution.bytes_inlined = total
    return resolution


def resolve(source: FileSource, reference: Reference, caps: Caps) -> Resolution:
    """The inline map for one reference, or why it cannot be built."""
    if reference.kind == "inline":
        return Resolution(files=json.loads(reference.raw), bytes_inlined=len(reference.raw))
    if reference.kind == "hf_seed_files":
        return resolve_seed_files(source, reference, caps)
    if reference.kind == "hf_dir":
        root = reference.path.rstrip("/") + "/"
        entries = [
            (path, size) for path, size in source.repo_tree(reference.repo, reference.revision) if path.startswith(root)
        ]
        return context_files(entries, root, lambda path: source.hf_file(reference.repo, reference.revision, path), caps)
    if reference.kind == "hf_archive":
        archive = source.archive_path(reference.repo, reference.revision, reference.archive)
        root = reference.subpath.rstrip("/") + "/"
        with tarfile.open(archive, "r:*") as handle:
            entries = [(member.name, member.size) for member in handle.getmembers() if member.isfile()]
            resolution = context_files(entries, root, lambda path: handle.extractfile(path).read(), caps)
            if not resolution.files:
                resolution.layout = [name for name, _ in entries[:LAYOUT_SAMPLE_NAMES]]
        return resolution
    if reference.kind == "facet_zip":
        archive = source.archive_path(reference.repo, reference.revision, reference.archive)
        root = reference.path.rstrip("/") + "/"
        with zipfile.ZipFile(archive) as handle:
            entries = [(info.filename, info.file_size) for info in handle.infolist() if not info.is_dir()]
            return context_files(entries, root, lambda path: handle.read(path), caps)
    if reference.kind == "github_tarball":
        archive = source.url_path(reference.url)
        with tarfile.open(archive, "r:*") as handle:
            members = [member for member in handle.getmembers() if member.isfile()]
            # A GitHub tarball wraps everything in `<repo>-<ref>/`, which is not part of the context.
            root = members[0].name.split("/", 1)[0] + "/" if members else ""
            entries = [(member.name, member.size) for member in members]
            return context_files(entries, root, lambda path: handle.extractfile(path).read(), caps)
    return Resolution(error=f"unsupported reference kind {reference.kind!r}")


def read_text(fs: Any, path: str) -> str:
    with fs.open(path, "rb") as handle:
        return handle.read().decode("utf-8")


def backup(fs: Any, path: str, workdir: Path) -> str:
    """Keep the pre-inline revision of an object once, under env_inline/backup."""
    target = f"{PREFIX}/env_inline/backup/{path.rsplit('/', 1)[-1]}"
    local = workdir / f"backup_{path.rsplit('/', 1)[-1]}"
    if not fs.exists(target):
        fs.get_file(path, str(local))
        put_file(fs, local, target)
        log.info("Backed up %s to %s", path, target)
    return target


def read_parquet(fs: Any, path: str) -> pa.Table:
    with fs.open(path, "rb") as handle:
        return pq.read_table(handle)


def put_file(fs: Any, local: Path, remote: str) -> None:
    fs.put_file(str(local), remote)


def load_pool(fs: Any, path: str, workdir: Path) -> pa.Table:
    local = workdir / "pool.parquet"
    fs.get_file(path, str(local))
    table = pq.read_table(local)
    log.info("Pool %s: %d rows, columns %s", path, table.num_rows, table.column_names)
    return table


def token() -> str | None:
    secret = Path("/run/rigging/secrets/HF_TOKEN")
    return secret.read_text(encoding="utf-8").strip() if secret.is_file() else None


def survey(table: pa.Table, source: FileSource) -> dict[str, Any]:
    """Classify each source's references and measure what a full inline would cost."""
    sources = table.column("SOURCE").to_pylist()
    values = table.column("ENVIRONMENT_FILES").to_pylist()
    environments = table.column("ENVIRONMENT").to_pylist()
    rows = collections.defaultdict(list)
    for index, value in enumerate(values):
        rows[sources[index]].append((index, value))

    report: dict[str, Any] = {"pool": POOL, "sources": {}}
    for name in sorted(rows):
        entries = rows[name]
        caps = SOURCE_CAPS.get(name, DEFAULT_CAPS)
        kinds = collections.Counter(classify(value) for _, value in entries)
        distinct = collections.Counter(value for _, value in entries if classify(value) not in {"empty", "inline"})
        samples = []
        pick_all = kinds.get("hf_dir", 0) or kinds.get("facet_zip", 0) or kinds.get("hf_seed_files", 0)
        picked = list(distinct.items())
        if not pick_all and len(picked) > ARCHIVE_SAMPLE_REFS:
            step = len(picked) / ARCHIVE_SAMPLE_REFS
            picked = [picked[int(index * step)] for index in range(ARCHIVE_SAMPLE_REFS)]
        elif not pick_all:
            picked = picked[:SAMPLE_REFS_PER_SOURCE]
        for value, count in picked:
            reference = parse_reference(value)
            resolution = resolve(source, reference, caps)
            samples.append(
                {
                    "reference": value[:400],
                    "rows": count,
                    "kind": reference.kind,
                    "files": len(resolution.files),
                    "bytes": resolution.bytes_inlined,
                    "skipped": [f"{path} ({size} B, {reason})" for path, size, reason in resolution.skipped[:5]],
                    "n_skipped": len(resolution.skipped),
                    "error": resolution.error,
                    "layout": resolution.layout,
                }
            )
        other_examples = [
            value[:1200] for value, _ in distinct.items() if classify(value) in {"other", "hf_seed_files"}
        ][:3]
        env_kinds = collections.Counter(
            "dockerfile_text" if (environments[index] or "").strip().upper().startswith("FROM") else "json"
            for index, _ in entries
            if (environments[index] or "").strip()
        )
        full = full_context_cost(source, distinct, caps) if "hf_dir" in kinds else None
        report["sources"][name] = {
            "rows": len(entries),
            "caps": dataclasses.asdict(caps),
            "kinds": dict(kinds),
            "distinct_references": len(distinct),
            "full_hf_dir_context": full,
            "samples": samples,
            "other_examples": other_examples,
            "environment_kinds": dict(env_kinds),
        }
        log.info(
            "SURVEY %-45s rows=%6d kinds=%s distinct=%d full=%s samples=%s",
            name,
            len(entries),
            dict(kinds),
            len(distinct),
            full,
            [
                (sample["kind"], sample["files"], sample["bytes"], sample["n_skipped"], sample["error"])
                for sample in samples
            ],
        )
    return report


def full_context_cost(source: FileSource, distinct: collections.Counter[str], caps: Caps) -> dict[str, Any]:
    """What inlining every file a source's HF directories name would cost, rows weighted."""
    total_files = 0
    total_bytes = 0
    over_cap = 0
    max_file = 0
    missing = 0
    for value, count in distinct.items():
        reference = parse_reference(value)
        if reference.kind != "hf_dir":
            continue
        root = reference.path.rstrip("/") + "/"
        entries = [
            (path, size) for path, size in source.repo_tree(reference.repo, reference.revision) if path.startswith(root)
        ]
        sizes = [size for path, size in entries if not is_ignored(path, root)]
        if not sizes:
            missing += count
            continue
        total_files += len(sizes) * count
        total_bytes += sum(sizes) * count
        over_cap += sum(1 for size in sizes if size > caps.file_bytes) * count
        max_file = max(max_file, max(sizes))
    return {
        "rows": sum(distinct.values()),
        "files": total_files,
        "bytes": total_bytes,
        "files_over_per_file_cap": over_cap,
        "max_file_bytes": max_file,
        "rows_without_files": missing,
    }


def apply_pool(table: pa.Table, source: FileSource) -> tuple[pa.Table, dict[str, Any], list[dict[str, Any]]]:
    """Inline every external reference that fits its source's budget; leave the rest with their reference."""
    names = table.column_names
    sources = table.column("SOURCE").to_pylist()
    values = table.column("ENVIRONMENT_FILES").to_pylist()
    task_ids = table.column("TASK_ID").to_pylist()
    keys = table.column("POOL_TASK_KEY").to_pylist()
    cache: dict[str, Resolution] = {}
    resolved: list[str] = []
    per_source: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    unresolved: list[dict[str, Any]] = []
    current = ""
    for index, value in enumerate(values):
        kind = classify(value)
        name = sources[index]
        if name != current:
            log.info(
                "source %s starts at row %d (%d unresolved, %d distinct references)",
                name,
                index,
                len(unresolved),
                len(cache),
            )
            current = name
        stats = per_source[name]
        stats[f"rows_{kind}"] += 1
        if kind == "empty":
            resolved.append("")
            continue
        if kind == "inline":
            stats["rows_already_inline"] += 1
            resolved.append(value)
            continue
        if name in EXTERNAL_ONLY:
            stats["rows_unresolved"] += 1
            unresolved.append(
                {
                    "task_id": task_ids[index],
                    "pool_task_key": keys[index],
                    "source": name,
                    "kind": kind,
                    "reason": EXTERNAL_ONLY[name],
                    "value": value[:400],
                }
            )
            resolved.append(value)
            continue
        if value not in cache:
            caps = SOURCE_CAPS.get(name, DEFAULT_CAPS)
            cache[value] = (
                Resolution(files=json.loads(value))
                if kind == "inline"
                else resolve(source, parse_reference(value), caps)
            )
            if len(cache) % 200 == 0:
                log.info("resolved %d distinct references (%d unresolved so far)", len(cache), len(unresolved))
        resolution = cache[value]
        if resolution.error:
            stats["rows_unresolved"] += 1
            unresolved.append(
                {
                    "task_id": task_ids[index],
                    "pool_task_key": keys[index],
                    "source": name,
                    "kind": kind,
                    "reason": resolution.error,
                    "value": value[:400],
                }
            )
            # The row keeps its own reference: a driver cannot mistake it for an inline map.
            resolved.append(value)
            continue
        payload = json.dumps(resolution.files, ensure_ascii=False)
        resolved.append(payload)
        stats["rows_inlined"] += 1
        stats["files_inlined"] += len(resolution.files)
        stats["bytes_inlined"] += len(payload)
        if (index + 1) % 50_000 == 0:
            log.info(
                "Inlined %d of %d rows (%d unresolved, %d distinct references)",
                index + 1,
                len(values),
                len(unresolved),
                len(cache),
            )
    log.info("Inlined rows: %d unresolved of %d", len(unresolved), len(values))

    column = "ENVIRONMENT_FILES"
    new_table = table.set_column(names.index(column), column, pa.array(resolved, type=pa.string()))
    if new_table.column("POOL_TASK_KEY").to_pylist() != keys:
        raise ValueError("POOL_TASK_KEY changed while inlining setup files")
    report = {
        "rows": len(values),
        "unresolved": len(unresolved),
        "per_source": {name: dict(stats) for name, stats in sorted(per_source.items())},
        "caps": {name: dataclasses.asdict(SOURCE_CAPS.get(name, DEFAULT_CAPS)) for name in sorted(per_source)},
    }
    return new_table, report, unresolved


def rewrite_shards(fs: Any, pool_path: str, pool_revision: str, workdir: Path) -> dict[str, Any]:
    """Point the shards table at the new pool and run every shard in its teacher's home region."""
    shards = read_parquet(fs, SHARDS)
    columns = {name: shards.column(name).to_pylist() for name in shards.column_names}
    for index, region in enumerate(columns["region"]):
        columns["execution_region"][index] = region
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
        "sha256": file_sha256(local),
    }


def rewrite_assignments(fs: Any, workdir: Path) -> dict[str, Any]:
    """Run every assignment in its teacher's home region."""
    assignments = read_parquet(fs, ASSIGNMENTS)
    columns = {name: assignments.column(name).to_pylist() for name in assignments.column_names}
    before = collections.Counter(
        pair for pair in zip(columns["region"], columns["execution_region"], strict=True) if pair[0] != pair[1]
    )
    for index, region in enumerate(columns["region"]):
        columns["execution_region"][index] = region
    table = pa.table(columns, schema=assignments.schema)
    local = workdir / "assignments.parquet"
    pq.write_table(table, local, compression="zstd", row_group_size=50_000)
    put_file(fs, local, ASSIGNMENTS)
    return {"assignments": table.num_rows, "moved_to_home_region": sum(before.values()), "sha256": file_sha256(local)}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rewrite_manifest(
    fs: Any, pool_path: str, pool_revision: str, syntax: dict[str, Any], workdir: Path
) -> dict[str, Any]:
    manifest = json.loads(read_text(fs, MANIFEST))
    manifest["pool"] = pool_path
    manifest["filtered_parquet"] = pool_path
    manifest["pool_revision"] = pool_revision
    manifest["env_inline"] = syntax["env_inline"]
    for row in manifest["shard_rows"]:
        row["pool"] = pool_path
        row["pool_revision"] = pool_revision
        row["execution_region"] = row["region"]
    local = workdir / "shard_manifest.json"
    local.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    put_file(fs, local, MANIFEST)
    return {"shard_rows": len(manifest["shard_rows"]), "sha256": file_sha256(local)}


def rewrite_audit(fs: Any, pool_revision: str, syntax: dict[str, Any], workdir: Path) -> dict[str, Any]:
    audit = json.loads(read_text(fs, AUDIT))
    audit["filtered_parquet"] = POOL_V2
    audit["filtered_parquet_sha256"] = pool_revision
    audit["env_inline"] = syntax["env_inline"]
    audit["shard_region_rule"] = "every shard runs in its teacher's home region (user ruling 2026-12-22 19:00)"
    if "shards" in syntax:
        audit["shards"]["parquet_sha256"] = syntax["shards"]["sha256"]
        audit["shards"]["execution_regions"] = syntax["shards"]["execution_regions"]
    if "assignments" in syntax:
        audit["assignments"] = syntax["assignments"]
    local = workdir / "pool_audit.json"
    local.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    put_file(fs, local, AUDIT)
    return {"sha256": file_sha256(local)}


def replace_markdown_section(text: str, heading: str, body: str, before: str) -> str:
    """Replace every copy of one `## <heading>` section and place the new one before `## <before>`."""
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
    inline = syntax["env_inline"]
    stats = inline["per_source"]
    inlined = sum(int(stats[name].get("rows_inlined", 0)) for name in stats)
    already = sum(int(stats[name].get("rows_already_inline", 0)) for name in stats)
    inlined_bytes = sum(int(stats[name].get("bytes_inlined", 0)) for name in stats)
    unresolved = inline["unresolved"]
    withholding = [
        f"| `{name}` | {stats[name].get('rows_inlined', 0):,} | {stats[name].get('rows_unresolved', 0):,} |"
        for name in sorted(stats)
        if stats[name].get("rows_unresolved")
    ]
    text = text.replace(
        "`seed_tasks.filtered.parquet` | the v4 parquet with eval-rule rows removed, plus a derived "
        "unique `POOL_TASK_KEY` |",
        "`seed_tasks.filtered.v2.parquet` | the v4 parquet with eval-rule rows removed, setup files "
        "inlined, and a derived unique `POOL_TASK_KEY` (the manifest's pool) |",
    )
    if "env_inline_report.json" not in text:
        text = text.replace(
            "| `atlas/api_sources.json` | immutable copy of the live Atlas response |",
            "| `atlas/api_sources.json` | immutable copy of the live Atlas response |\n"
            "| `env_inline_report.json` | per-source setup-file counts, budget, references and outcomes |\n"
            "| `env_inline_unresolved.parquet` | every row whose context stays external, with its reason |",
        )
    text = text.replace(
        "  parquet in this prefix and `pool_revision` is its sha256; `source_pool` and\n"
        "  `source_pool_sha256` name the original v4 artifact.",
        f"  parquet in this prefix (`seed_tasks.filtered.v2.parquet`, sha256 `{pool_revision}`) and\n"
        "  `pool_revision` is its sha256; `source_pool` and `source_pool_sha256` name the original\n"
        "  v4 artifact. `seed_tasks.filtered.parquet` is the pre-inline revision.",
    )
    section = (
        f"{inlined:,} rows were given an inline setup map ({inlined_bytes / 1e6:.0f} MB of files), and\n"
        f"{already:,} already carried one. {unresolved:,} rows keep their own external reference\n"
        "instead, because their build context does not fit the inline budget: a context that loses one\n"
        "file would run the task broken, so a reference is inlined whole or not at all. The budget is\n"
        f"{DEFAULT_CAPS.file_bytes:,} B per file and {DEFAULT_CAPS.task_bytes:,} B per task, widened for\n"
        "the sources that fit a larger budget (see the `caps` field of `env_inline_report.json`).\n"
        "Sources with rows left unresolved:\n\n"
        "| source | rows inlined | rows left with their reference |\n| --- | ---: | ---: |\n"
        + ("\n".join(withholding) if withholding else "| none | | |")
        + "\n\n`WebUniverse-NSL/WebUniverse-Env (fuzzed)` is not inlined at any budget: every task's\n"
        "build context is the web app the task edits, 0.01-1.5 MB of inline-sized files plus 0.3-10 MB\n"
        "of assets per task, and most of its references name a subpath the archive does not contain.\n"
        "The reason for every withheld row is in `env_inline_unresolved.parquet`, and\n"
        "`env_inline_report.json` records each source's counts, budget, references and the largest file\n"
        "each withheld context names. A reference is resolved at its pinned revision only: an HF dataset\n"
        "directory at `@<commit>`, an HF archive plus subpath, a FACET zip plus task directory, a\n"
        "GitHub tarball at `tar.gz/<commit>`, or a seed-file pointer's parquet row. Dockerfiles are\n"
        "already inline in `ENVIRONMENT`, so they stay out of `ENVIRONMENT_FILES`; `tests/`,\n"
        "`solution/` and `verifier/` directories are never part of a build context. An absolute setup\n"
        "path is not a build-context file: the driver uploads it into the machine at that path.\n\n"
        "Every shard, agentic or not, runs in its teacher's home region against that region's\n"
        "in-cluster endpoint, so `region` and `execution_region` are equal on every shard row.\n\n"
        "`POOL_TASK_KEY` is derived from the v4 row content before inlining, so inlining a row's\n"
        "setup files never renames a task or a shard.\n"
    )
    text = replace_markdown_section(text, "Setup files", section, "Eval rule")
    if "seed_tasks.filtered.v2.parquet" not in text:
        raise ValueError("The README did not have the anchors this pass rewrites")
    local = workdir / "README.md"
    local.write_text(text, encoding="utf-8")
    put_file(fs, local, README)
    return {"sha256": file_sha256(local)}


def verify(fs: Any, workdir: Path) -> dict[str, Any]:
    """Read the rewritten artifacts back and prove the pool, shard ids and coverage did not move."""
    report = json.loads(read_text(fs, REPORT))
    pool_revision = report["env_inline"]["pool_revision"]
    old_pool = read_parquet(fs, f"{PREFIX}/env_inline/backup/seed_tasks.filtered.parquet")
    new_pool = read_parquet(fs, f"{PREFIX}/seed_tasks.filtered.v2.parquet")
    if old_pool.num_rows != new_pool.num_rows:
        raise ValueError(f"The new pool changes the row count: {old_pool.num_rows} -> {new_pool.num_rows}")
    if old_pool.column("POOL_TASK_KEY").to_pylist() != new_pool.column("POOL_TASK_KEY").to_pylist():
        raise ValueError("The new pool changes a POOL_TASK_KEY value or its order")
    if old_pool.column("TASK_ID").to_pylist() != new_pool.column("TASK_ID").to_pylist():
        raise ValueError("The new pool changes a TASK_ID value or its order")
    local = workdir / "seed_tasks.filtered.v2.parquet"
    fs.get_file(f"{PREFIX}/seed_tasks.filtered.v2.parquet", str(local))
    if file_sha256(local) != pool_revision:
        raise ValueError("The published pool sha256 does not match the recorded pool_revision")

    kinds = collections.Counter()
    for value in new_pool.column("ENVIRONMENT_FILES").to_pylist():
        kind = classify(value)
        kinds[kind] += 1
        if kind == "inline":
            parsed = json.loads(value)
            if not all(isinstance(item, str) for item in parsed.values()):
                raise ValueError("An inline setup map carries a non-string value")
        if kind == "hf_seed_files":
            parsed = json.loads(value)
            strings = {path: item for path, item in parsed.items() if path != "__hf_seed_files__"}
            if not all(isinstance(item, str) for item in strings.values()):
                raise ValueError("A seed-file inline map carries a non-string value")
            if not isinstance(parsed["__hf_seed_files__"], list):
                raise ValueError("A seed-file map's pointer is not a list")
    unresolved = read_parquet(fs, UNRESOLVED)
    if unresolved.num_rows != report["env_inline"]["unresolved"]:
        raise ValueError("The unresolved sidecar does not match the report")
    held = dict(
        zip(
            unresolved.column("pool_task_key").to_pylist(),
            unresolved.column("value").to_pylist(),
            strict=True,
        )
    )
    old_values = old_pool.column("ENVIRONMENT_FILES").to_pylist()
    new_values = new_pool.column("ENVIRONMENT_FILES").to_pylist()
    keys = new_pool.column("POOL_TASK_KEY").to_pylist()
    changed = 0
    for index, key in enumerate(keys):
        if old_values[index] != new_values[index]:
            changed += 1
            if key in held:
                raise ValueError(f"A held row changed its setup reference: {key}")
    inlined = sum(int(stats.get("rows_inlined", 0)) for stats in report["env_inline"]["per_source"].values())
    if changed != inlined:
        raise ValueError(f"{changed} rows changed but the report counts {inlined} inlined rows")

    shards = read_parquet(fs, SHARDS)
    old_shards = read_parquet(fs, f"{PREFIX}/env_inline/backup/shards.parquet")
    columns = {name: shards.column(name).to_pylist() for name in shards.column_names}
    before = {name: old_shards.column(name).to_pylist() for name in old_shards.column_names}
    for name in ("shard_id", "n_tasks", "task_keys_sha256", "source", "teacher", "agentic", "harness"):
        if columns[name] != before[name]:
            raise ValueError(f"The shard table changes {name}")
    if set(columns["pool"]) != {f"{PREFIX}/seed_tasks.filtered.v2.parquet"}:
        raise ValueError("A shard row does not point at the new pool")
    if set(columns["pool_revision"]) != {pool_revision}:
        raise ValueError("A shard row does not carry the new pool revision")
    if columns["execution_region"] != columns["region"]:
        raise ValueError("A shard row does not run in its teacher's home region")

    assignments = read_parquet(fs, ASSIGNMENTS)
    old_assignments = read_parquet(fs, f"{PREFIX}/env_inline/backup/assignments.parquet")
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
    assignment_regions = assignments.column("execution_region").to_pylist()
    if assignment_regions != assignments.column("region").to_pylist():
        raise ValueError("An assignment row does not run in its teacher's home region")

    manifest = json.loads(read_text(fs, MANIFEST))
    if manifest["pool"] != f"{PREFIX}/seed_tasks.filtered.v2.parquet" or manifest["pool_revision"] != pool_revision:
        raise ValueError("The manifest does not name the new pool")
    if any(row["pool_revision"] != pool_revision for row in manifest["shard_rows"]):
        raise ValueError("A manifest shard row does not carry the new pool revision")
    if any(row["execution_region"] != row["region"] for row in manifest["shard_rows"]):
        raise ValueError("A manifest shard row does not run in its teacher's home region")
    return {
        "pool_rows": new_pool.num_rows,
        "pool_revision": pool_revision,
        "environment_files_kinds": dict(kinds),
        "unresolved_rows": unresolved.num_rows,
        "shards": shards.num_rows,
        "assignments": assignments.num_rows,
        "assignment_digest": sha256_bytes(
            "\n".join(f"{key}|{teacher}|{shard}" for key, teacher, shard in triple).encode()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=(MODE_SURVEY, MODE_APPLY, MODE_VERIFY, MODE_REPORT), required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--only", default="", help="comma-separated source names for a pilot run")
    args = parser.parse_args()
    log.info("inline_env_files %s revision=%s pool=%s", args.mode, args.revision, args.pool)
    # A stalled HF fetch must fail and retry instead of blocking the whole pass.
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    # The hub logs every HTTP request at INFO, which would bury this pass's own record.
    for name in ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock"):
        logging.getLogger(name).setLevel(logging.WARNING)

    fs, _ = fsspec.core.url_to_fs(PREFIX)
    api = HfApi(token=token())
    with tempfile.TemporaryDirectory(prefix="inline_env_") as workdir_text:
        workdir = Path(workdir_text)
        source = FileSource(api, token(), workdir)
        if args.mode == MODE_VERIFY:
            log.info("VERIFY_OK %s", json.dumps(verify(fs, workdir), sort_keys=True))
            return
        if args.mode == MODE_REPORT:
            report = json.loads(read_text(fs, REPORT))
            pool_revision = report["env_inline"]["pool_revision"]
            readme = rewrite_readme(fs, pool_revision, report, workdir)
            audit = rewrite_audit(fs, pool_revision, report, workdir)
            log.info("REPORT_OK %s", json.dumps({"readme": readme, "audit": audit}, sort_keys=True))
            return
        table = load_pool(fs, args.pool, workdir)
        if args.only:
            keep = set(args.only.split(","))
            mask = [name in keep for name in table.column("SOURCE").to_pylist()]
            table = table.filter(pa.array(mask))
            log.info("Pilot run over %d rows from %s", table.num_rows, sorted(keep))
        if args.mode == MODE_SURVEY:
            report = survey(table, source)
            local = workdir / "survey.json"
            local.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            slug = re.sub(r"[^a-z0-9]+", "-", args.only.lower()).strip("-")
            put_file(fs, local, f"{PREFIX}/env_inline/survey{'-' + slug if slug else ''}.json")
            return

        new_table, inline_report, unresolved = apply_pool(table, source)
        local = workdir / "seed_tasks.filtered.v2.parquet"
        pq.write_table(new_table, local, compression="zstd", row_group_size=10_000)
        pool_revision = file_sha256(local)
        put_file(fs, local, POOL_V2)
        log.info("Wrote %s (%d rows, sha256 %s)", POOL_V2, new_table.num_rows, pool_revision)

        unresolved_table = pa.Table.from_pylist(
            unresolved,
            schema=pa.schema(
                [
                    ("task_id", pa.string()),
                    ("pool_task_key", pa.string()),
                    ("source", pa.string()),
                    ("kind", pa.string()),
                    ("reason", pa.string()),
                    ("value", pa.string()),
                ]
            ),
        )
        resolved_path = workdir / "env_inline_unresolved.parquet"
        pq.write_table(unresolved_table, resolved_path, compression="zstd")
        put_file(fs, resolved_path, UNRESOLVED)

        syntax = {
            "env_inline": {
                "pool": POOL_V2,
                "pool_revision": pool_revision,
                "caps": {"file_bytes": MAX_FILE_BYTES, "task_bytes": MAX_TASK_BYTES},
                **inline_report,
            }
        }
        for path in (SHARDS, ASSIGNMENTS, MANIFEST, AUDIT, README, POOL):
            backup(fs, path, workdir)
        syntax["shards"] = rewrite_shards(fs, POOL_V2, pool_revision, workdir)
        syntax["assignments"] = rewrite_assignments(fs, workdir)
        manifest = rewrite_manifest(fs, POOL_V2, pool_revision, syntax, workdir)
        audit = rewrite_audit(fs, pool_revision, syntax, workdir)
        readme = rewrite_readme(fs, pool_revision, syntax, workdir)
        report = {
            **syntax,
            "manifest": manifest,
            "audit": audit,
            "readme": readme,
            "code_revision": args.revision,
        }
        report_path = workdir / "env_inline_report.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        put_file(fs, report_path, REPORT)
        log.info("INLINE_DONE %s", json.dumps({"pool_revision": pool_revision, **inline_report}, sort_keys=True))


if __name__ == "__main__":
    main()
