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
# Directories a task's own Dockerfile never copies into the image; the pool builder
# already dropped them from its archived contexts.
IGNORED_DIRECTORIES = ("solution", "tests", "verifier")
IGNORED_ROOT_FILES = ("instruction.md", "task.yaml", "task.yml", "task.toml")
DOCKERFILE_NAMES = ("dockerfile",)
SAMPLE_REFS_PER_SOURCE = 2
ARCHIVE_SAMPLE_REFS = 24

MODE_SURVEY = "survey"
MODE_APPLY = "apply"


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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def classify(value: str | None) -> str:
    """One of empty, inline, hf_dir, hf_archive, facet_zip, github_tarball, other."""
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


def context_files(entries: list[tuple[str, int]], root: str, read: Any) -> Resolution:
    """Inline the entries under `root`, caps applied, keeping each path relative to the context root."""
    resolution = Resolution()
    total = 0
    for path, size in entries:
        if not path.startswith(root) or is_ignored(path, root):
            continue
        relative = path[len(root) :].lstrip("/")
        if size > MAX_FILE_BYTES:
            resolution.skipped.append((relative, size, "over_file_cap"))
            continue
        if total + size > MAX_TASK_BYTES:
            resolution.skipped.append((relative, size, "over_task_cap"))
            continue
        raw = read(path)
        payload = encode_payload(raw)
        resolution.files[relative] = payload
        total += len(payload)
    resolution.bytes_inlined = total
    if not resolution.files and resolution.skipped:
        resolution.error = "every file exceeds the inline caps"
    return resolution


def resolve(source: FileSource, reference: Reference) -> Resolution:
    """The inline map for one reference."""
    if reference.kind == "inline":
        return Resolution(files=json.loads(reference.raw), bytes_inlined=len(reference.raw))
    if reference.kind == "hf_dir":
        root = reference.path.rstrip("/") + "/"
        entries = [
            (path, size) for path, size in source.repo_tree(reference.repo, reference.revision) if path.startswith(root)
        ]
        return context_files(entries, root, lambda path: source.hf_file(reference.repo, reference.revision, path))
    if reference.kind == "hf_archive":
        archive = source.archive_path(reference.repo, reference.revision, reference.archive)
        root = reference.subpath.rstrip("/") + "/"
        with tarfile.open(archive, "r:*") as handle:
            entries = [(member.name, member.size) for member in handle.getmembers() if member.isfile()]
            return context_files(entries, root, lambda path: handle.extractfile(path).read())
    if reference.kind == "facet_zip":
        archive = source.archive_path(reference.repo, reference.revision, reference.archive)
        root = reference.path.rstrip("/") + "/"
        with zipfile.ZipFile(archive) as handle:
            entries = [(info.filename, info.file_size) for info in handle.infolist() if not info.is_dir()]
            return context_files(entries, root, lambda path: handle.read(path))
    if reference.kind == "github_tarball":
        archive = source.url_path(reference.url)
        with tarfile.open(archive, "r:*") as handle:
            members = [member for member in handle.getmembers() if member.isfile()]
            # A GitHub tarball wraps everything in `<repo>-<ref>/`, which is not part of the context.
            root = members[0].name.split("/", 1)[0] + "/" if members else ""
            entries = [(member.name, member.size) for member in members]
            return context_files(entries, root, lambda path: handle.extractfile(path).read())
    return Resolution(error=f"unsupported reference kind {reference.kind!r}")


def read_text(fs: Any, path: str) -> str:
    with fs.open(path, "rb") as handle:
        return handle.read().decode("utf-8")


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
        kinds = collections.Counter(classify(value) for _, value in entries)
        distinct = collections.Counter(value for _, value in entries if classify(value) not in {"empty", "inline"})
        samples = []
        archive_kind = any(kind in kinds for kind in ("hf_archive",))
        picked = list(distinct.items())
        if archive_kind and len(picked) > ARCHIVE_SAMPLE_REFS:
            step = len(picked) / ARCHIVE_SAMPLE_REFS
            picked = [picked[int(index * step)] for index in range(ARCHIVE_SAMPLE_REFS)]
        else:
            picked = picked[:SAMPLE_REFS_PER_SOURCE]
        for value, count in picked:
            reference = parse_reference(value)
            resolution = resolve(source, reference)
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
                }
            )
        other_examples = [value[:1200] for value, _ in distinct.items() if classify(value) == "other"][:3]
        env_kinds = collections.Counter(
            "dockerfile_text" if (environments[index] or "").strip().upper().startswith("FROM") else "json"
            for index, _ in entries
            if (environments[index] or "").strip()
        )
        full = full_context_cost(source, distinct) if "hf_dir" in kinds else None
        report["sources"][name] = {
            "rows": len(entries),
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


def full_context_cost(source: FileSource, distinct: collections.Counter[str]) -> dict[str, Any]:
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
        files = sum(1 for path, _ in entries if not is_ignored(path, root) and path.startswith(root))
        sizes = [size for path, size in entries if not is_ignored(path, root)]
        if not sizes:
            missing += count
            continue
        total_files += files * count
        total_bytes += sum(sizes) * count
        over_cap += sum(1 for size in sizes if size > MAX_FILE_BYTES) * count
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
    """Inline every external reference and return the new pool table, a report and the unresolved rows."""
    names = table.column_names
    sources = table.column("SOURCE").to_pylist()
    values = table.column("ENVIRONMENT_FILES").to_pylist()
    task_ids = table.column("TASK_ID").to_pylist()
    keys = table.column("POOL_TASK_KEY").to_pylist()
    cache: dict[str, Resolution] = {}
    resolved: list[str] = []
    per_source: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    per_source_files: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    unresolved: list[dict[str, Any]] = []
    already_inline = 0
    for index, value in enumerate(values):
        kind = classify(value)
        name = sources[index]
        stats = per_source[name]
        stats[f"rows_{kind}"] += 1
        if kind in {"empty", "other"}:
            if kind == "other":
                unresolved.append(
                    {
                        "task_id": task_ids[index],
                        "pool_task_key": keys[index],
                        "source": name,
                        "reason": "unsupported ENVIRONMENT_FILES value",
                        "value": (value or "")[:400],
                    }
                )
                stats["rows_unresolved"] += 1
            resolved.append("")
            continue
        reference = parse_reference(value)
        if value not in cache:
            cache[value] = resolve(source, reference) if kind != "inline" else Resolution(files=json.loads(value))
        resolution = cache[value]
        if resolution.error:
            stats["rows_unresolved"] += 1
            unresolved.append(
                {
                    "task_id": task_ids[index],
                    "pool_task_key": keys[index],
                    "source": name,
                    "reason": resolution.error,
                    "value": value[:400],
                }
            )
            resolved.append("")
            continue
        if kind == "inline":
            already_inline += 1
            stats["rows_already_inline"] += 1
            resolved.append(value)
            continue
        payload = json.dumps(resolution.files, ensure_ascii=False)
        resolved.append(payload)
        stats["rows_inlined"] += 1
        for _, size, reason in resolution.skipped:
            per_source_files[name][f"skipped_{reason}"] += 1
            per_source_files[name][f"skipped_bytes_{reason}"] += size
        per_source_files[name]["files_inlined"] += len(resolution.files)
        per_source_files[name]["bytes_inlined"] += len(payload)
        per_source_files[name]["distinct_references"] += 1
        if resolution.skipped:
            stats["rows_inlined_partial"] += 1
        if (index + 1) % 50_000 == 0:
            log.info(
                "Inlined %d of %d rows (%d unresolved, %d distinct references)",
                index + 1,
                len(values),
                len(unresolved),
                len(cache),
            )
    log.info("Inlined rows: %d already inline, %d unresolved of %d", already_inline, len(unresolved), len(values))

    column = "ENVIRONMENT_FILES"
    new_table = table.set_column(names.index(column), column, pa.array(resolved, type=pa.string()))
    if new_table.column("POOL_TASK_KEY").to_pylist() != keys:
        raise ValueError("POOL_TASK_KEY changed while inlining setup files")
    report = {
        "rows": len(values),
        "already_inline": already_inline,
        "unresolved": len(unresolved),
        "per_source": {
            name: {**dict(stats), **{f"file_{key}": count for key, count in per_source_files[name].items()}}
            for name, stats in sorted(per_source.items())
        },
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
    local = workdir / "pool_audit.json"
    local.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    put_file(fs, local, AUDIT)
    return {"sha256": file_sha256(local)}


def rewrite_readme(fs: Any, pool_revision: str, syntax: dict[str, Any], workdir: Path) -> dict[str, Any]:
    text = read_text(fs, README)
    inline = syntax["env_inline"]
    stats = inline["per_source"]
    inlined = sum(stats[name].get("rows_inlined", 0) for name in stats)
    partial = sum(stats[name].get("rows_inlined_partial", 0) for name in stats)
    unresolved = inline["unresolved"]
    text = text.replace(
        "| `seed_tasks.filtered.parquet` | the v4 parquet with eval-rule rows removed, plus a derived "
        "unique `POOL_TASK_KEY` |",
        "| `seed_tasks.filtered.v2.parquet` | the v4 parquet with eval-rule rows removed, setup files "
        "inlined, and a derived unique `POOL_TASK_KEY` (the manifest's pool) |",
    )
    text = text.replace(
        "  parquet in this prefix and `pool_revision` is its sha256; `source_pool` and\n"
        "  `source_pool_sha256` name the original v4 artifact.",
        f"  parquet in this prefix (`seed_tasks.filtered.v2.parquet`, sha256 `{pool_revision}`) and\n"
        "  `pool_revision` is its sha256; `source_pool` and `source_pool_sha256` name the original\n"
        "  v4 artifact. `seed_tasks.filtered.parquet` is the pre-inline revision.",
    )
    section = (
        "\n## Setup files\n\n"
        f"{inlined} rows carry inlined setup files, {partial} of them with at least one file over the\n"
        f"inline caps (per file {MAX_FILE_BYTES} B, per task {MAX_TASK_BYTES} B). {unresolved} rows\n"
        "could not be inlined and have empty `ENVIRONMENT_FILES`; they are itemised in\n"
        "`env_inline_unresolved.parquet` and `env_inline_report.json` names every source's counts,\n"
        "the reference each row named and the files that were skipped. A reference is resolved at its\n"
        "pinned revision only: an HF dataset directory at `@<commit>`, an HF archive plus subpath, a\n"
        "FACET zip plus task directory, or a GitHub tarball at `tar.gz/<commit>`. Dockerfiles are\n"
        "already inline in `ENVIRONMENT`, so they stay out of `ENVIRONMENT_FILES`; `tests/`,\n"
        "`solution/` and `verifier/` directories are never part of a build context.\n\n"
        "Every shard, agentic or not, runs in its teacher's home region against that region's\n"
        "in-cluster endpoint, so `region` and `execution_region` are equal on every shard row.\n\n"
        "`POOL_TASK_KEY` is derived from the v4 row content before inlining, so inlining a row's\n"
        "setup files never renames a task or a shard.\n"
    )
    text = text.replace("\n## Eval rule\n", section + "\n## Eval rule\n")
    local = workdir / "README.md"
    local.write_text(text, encoding="utf-8")
    put_file(fs, local, README)
    return {"sha256": file_sha256(local)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=(MODE_SURVEY, MODE_APPLY), required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--pool", default=POOL)
    parser.add_argument("--only", default="", help="comma-separated source names for a pilot run")
    args = parser.parse_args()
    log.info("inline_env_files %s revision=%s pool=%s", args.mode, args.revision, args.pool)

    fs, _ = fsspec.core.url_to_fs(PREFIX)
    api = HfApi(token=token())
    with tempfile.TemporaryDirectory(prefix="inline_env_") as workdir_text:
        workdir = Path(workdir_text)
        source = FileSource(api, token(), workdir)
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
            put_file(fs, local, f"{PREFIX}/env_inline/survey.json")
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
        shards = rewrite_shards(fs, POOL_V2, pool_revision, workdir)
        assignments = rewrite_assignments(fs, workdir)
        manifest = rewrite_manifest(fs, POOL_V2, pool_revision, syntax, workdir)
        audit = rewrite_audit(fs, pool_revision, syntax, workdir)
        readme = rewrite_readme(fs, pool_revision, syntax, workdir)
        report = {
            **syntax,
            "shards": shards,
            "assignments": assignments,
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
