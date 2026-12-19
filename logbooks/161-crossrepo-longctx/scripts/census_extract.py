#!/usr/bin/env python3
"""Parallel in-region Stack v3 resolvability census & global package index extractor (scales to all 8,196 shards)."""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crossrepo.licenses import classify_file_license
from crossrepo.parsers import (
    PYPI_DIST_TO_IMPORT,
    PYTHON_STDLIB,
    estimate_tokens,
    is_go_stdlib,
    parse_cargo_toml,
    parse_go_file,
    parse_go_mod,
    parse_jsts_file,
    parse_package_json,
    parse_pyproject_toml,
    parse_python_file,
    parse_rust_file,
    parse_setup_cfg,
    parse_setup_py,
    resolve_python_relative_module,
)

PROVIDERS_SCHEMA = pa.schema(
    [
        pa.field("lang", pa.string()),
        pa.field("pkg_name", pa.string()),
        pa.field("repo_id", pa.int64()),
        pa.field("repo_path", pa.string()),
        pa.field("commit_id", pa.string()),
        pa.field("shard_idx", pa.int32()),
        pa.field("stars", pa.int32()),
        pa.field("is_fork", pa.bool_()),
        pa.field("is_permissive", pa.bool_()),
        pa.field("has_manifest", pa.bool_()),
        pa.field("num_files", pa.int32()),
        pa.field("total_tokens", pa.int64()),
    ]
)

REPO_EDGES_SCHEMA = pa.schema(
    [
        pa.field("lang", pa.string()),
        pa.field("repo_id", pa.int64()),
        pa.field("repo_path", pa.string()),
        pa.field("commit_id", pa.string()),
        pa.field("shard_idx", pa.int32()),
        pa.field("stars", pa.int32()),
        pa.field("is_fork", pa.bool_()),
        pa.field("is_permissive", pa.bool_()),
        pa.field("num_files", pa.int32()),
        pa.field("total_tokens", pa.int64()),
        pa.field("same_repo_imports", pa.int32()),
        pa.field("stdlib_imports", pa.int32()),
        pa.field("external_imports_total", pa.int32()),
        pa.field("unresolved_local_imports", pa.int32()),
        pa.field("intra_repo_max_depth", pa.int32()),
        pa.field("external_pkgs", pa.list_(pa.string())),
        pa.field("external_pkg_counts", pa.list_(pa.int32())),
    ]
)

JSTS_LANGS = {"JavaScript", "TypeScript", "TSX", "JSX"}
JSTS_EXTS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")

# Generic Python directory names that cause false-positive cross-repo collisions if indexed without a manifest
GENERIC_PY_PKG_NAMES: frozenset[str] = frozenset(
    {
        "admin",
        "api",
        "app",
        "apps",
        "auth",
        "base",
        "bench",
        "benchmarks",
        "bin",
        "build",
        "cli",
        "client",
        "cmd",
        "common",
        "conf",
        "config",
        "configs",
        "conftest",
        "constants",
        "core",
        "data",
        "database",
        "db",
        "demo",
        "demos",
        "dist",
        "doc",
        "docs",
        "engine",
        "env",
        "errors",
        "eval",
        "example",
        "examples",
        "exceptions",
        "experiments",
        "forms",
        "helper",
        "helpers",
        "include",
        "internal",
        "io",
        "lib",
        "libs",
        "log",
        "logging",
        "main",
        "manage",
        "metrics",
        "migrations",
        "misc",
        "model",
        "models",
        "module",
        "modules",
        "net",
        "ops",
        "pkg",
        "plugins",
        "proto",
        "python",
        "run",
        "runner",
        "sample",
        "samples",
        "schema",
        "schemas",
        "script",
        "scripts",
        "server",
        "service",
        "services",
        "settings",
        "setup",
        "shared",
        "src",
        "static",
        "tasks",
        "templates",
        "test",
        "testing",
        "tests",
        "tool",
        "tools",
        "train",
        "types",
        "urls",
        "util",
        "utilities",
        "utils",
        "views",
        "web",
        "worker",
        "workers",
    }
)


def deduplicate_files(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for f in files:
        key = (f.get("file_path") or "", f.get("content_id") or "")
        seen.setdefault(key, f)
    return list(seen.values())


def _compute_dag_max_depth(adj: dict[str, set[str]]) -> int:
    if not adj:
        return 0
    memo: dict[str, int] = {}
    visiting: set[str] = set()

    def dfs(u: str, depth_cap: int = 32) -> int:
        if u in memo:
            return memo[u]
        if u in visiting or depth_cap <= 0:
            return 0
        visiting.add(u)
        best = 0
        for v in adj.get(u, ()):
            if v != u and v in adj:
                cand = 1 + dfs(v, depth_cap - 1)
                if cand > best:
                    best = cand
        visiting.remove(u)
        memo[u] = best
        return best

    max_d = 0
    for node in adj:
        d = dfs(node)
        if d > max_d:
            max_d = d
    return max_d


def _analyze_go_repo(
    files: list[dict[str, Any]],
    repo_path: str,
) -> tuple[list[str], bool, int, int, int, int, int, int, collections.Counter[str], int]:
    go_files = [
        f
        for f in files
        if (f.get("file_path") or "").endswith(".go") and not bool(f.get("is_vendor"))
    ]
    if not go_files:
        return [], False, 0, 0, 0, 0, 0, 0, collections.Counter(), 0

    mod_path: str | None = None
    has_manifest = False
    for f in files:
        fp = f.get("file_path") or ""
        if fp == "go.mod" or fp.endswith("/go.mod"):
            info = parse_go_mod(f.get("content") or "")
            if info:
                mod_path = info.module_path
                has_manifest = True
                if fp == "go.mod":
                    break

    if not mod_path and repo_path and "/" in repo_path:
        mod_path = f"github.com/{repo_path}"

    dirs_present: set[str] = set()
    dir_tokens = 0
    for f in go_files:
        fp = f.get("file_path") or ""
        d = str(PurePosixPath(fp).parent)
        dirs_present.add("" if d == "." else d)
        dir_tokens += estimate_tokens(int(f.get("size_bytes") or len(f.get("content") or "")))

    same_repo = 0
    stdlib = 0
    ext_total = 0
    unresolved_local = 0
    ext_counter: collections.Counter[str] = collections.Counter()
    dir_adj: dict[str, set[str]] = {d: set() for d in dirs_present}

    for f in go_files:
        fp = f.get("file_path") or ""
        cur_dir = str(PurePosixPath(fp).parent)
        cur_dir = "" if cur_dir == "." else cur_dir
        ginfo = parse_go_file(f.get("content") or "", extract_symbols=False)
        for _alias, imp in ginfo.imports:
            if mod_path and (imp == mod_path or imp.startswith(mod_path + "/")):
                sub = "" if imp == mod_path else imp[len(mod_path) + 1 :]
                if sub in dirs_present:
                    same_repo += 1
                    dir_adj[cur_dir].add(sub)
                else:
                    unresolved_local += 1
            elif is_go_stdlib(imp):
                stdlib += 1
            else:
                ext_total += 1
                ext_counter[imp] += 1

    max_depth = _compute_dag_max_depth(dir_adj)
    provided = [mod_path] if mod_path else []
    return (
        provided,
        has_manifest,
        len(go_files),
        dir_tokens,
        same_repo,
        stdlib,
        ext_total,
        unresolved_local,
        ext_counter,
        max_depth,
    )


def _analyze_python_repo(
    files: list[dict[str, Any]],
) -> tuple[list[str], bool, int, int, int, int, int, int, collections.Counter[str], int]:
    py_files = [
        f
        for f in files
        if (f.get("file_path") or "").endswith(".py") and not bool(f.get("is_vendor"))
    ]
    if not py_files:
        return [], False, 0, 0, 0, 0, 0, 0, collections.Counter(), 0

    has_manifest = False
    manifest_pkgs: list[str] = []
    for f in files:
        fp = f.get("file_path") or ""
        name = PurePosixPath(fp).name
        if name == "pyproject.toml":
            info = parse_pyproject_toml(f.get("content") or "")
            has_manifest = True
            if info.dist_name:
                mapped = PYPI_DIST_TO_IMPORT.get(info.dist_name, info.dist_name.replace("-", "_"))
                manifest_pkgs.append(mapped.split(".")[0])
        elif name == "setup.cfg":
            info = parse_setup_cfg(f.get("content") or "")
            has_manifest = True
            if info.dist_name:
                mapped = PYPI_DIST_TO_IMPORT.get(info.dist_name, info.dist_name.replace("-", "_"))
                manifest_pkgs.append(mapped.split(".")[0])
        elif name == "setup.py":
            info = parse_setup_py(f.get("content") or "")
            has_manifest = True
            if info.dist_name:
                mapped = PYPI_DIST_TO_IMPORT.get(info.dist_name, info.dist_name.replace("-", "_"))
                manifest_pkgs.append(mapped.split(".")[0])

    mod_to_file: dict[str, str] = {}
    init_top_pkgs: set[str] = set()
    all_top_pkgs: set[str] = set()
    total_tokens = 0
    for f in py_files:
        fp = f.get("file_path") or ""
        total_tokens += estimate_tokens(int(f.get("size_bytes") or len(f.get("content") or "")))
        parts = list(PurePosixPath(fp).parts)
        if not parts:
            continue
        norm_parts = parts[1:] if parts[0] == "src" and len(parts) > 1 else parts
        if norm_parts[-1] == "__init__.py":
            mod_parts = norm_parts[:-1]
            if len(mod_parts) == 1:
                init_top_pkgs.add(mod_parts[0])
        else:
            mod_parts = norm_parts[:-1] + [norm_parts[-1][:-3]]
        if mod_parts:
            mod_name = ".".join(mod_parts)
            mod_to_file[mod_name] = fp
            all_top_pkgs.add(mod_parts[0])

    # High-precision provider indexing: only index repos with an explicit packaging manifest
    # (pyproject.toml / setup.py / setup.cfg), using manifest dist_name + non-generic __init__.py top-level packages.
    provided_pkgs: list[str] = []
    if has_manifest:
        provided_pkgs.extend(manifest_pkgs)
        for pkg in sorted(init_top_pkgs):
            if pkg not in GENERIC_PY_PKG_NAMES and len(pkg) >= 2:
                provided_pkgs.append(pkg)
    provided_pkgs = list(
        dict.fromkeys(
            p
            for p in provided_pkgs
            if p and p not in PYTHON_STDLIB and p not in GENERIC_PY_PKG_NAMES
        )
    )

    same_repo = 0
    stdlib = 0
    ext_total = 0
    unresolved_local = 0
    ext_counter: collections.Counter[str] = collections.Counter()
    file_adj: dict[str, set[str]] = {f.get("file_path") or "": set() for f in py_files}

    for f in py_files:
        fp = f.get("file_path") or ""
        pinfo = parse_python_file(f.get("content") or "", extract_symbols=False)
        for imp in pinfo.imports:
            if imp.level > 0:
                resolved_mod = resolve_python_relative_module(fp, imp.level, imp.module)
                target = mod_to_file.get(resolved_mod)
                if not target and imp.names:
                    for nm in imp.names:
                        cand = f"{resolved_mod}.{nm}" if resolved_mod else nm
                        if cand in mod_to_file:
                            target = mod_to_file[cand]
                            break
                if target:
                    same_repo += 1
                    file_adj[fp].add(target)
                else:
                    unresolved_local += 1
            else:
                if not imp.module:
                    continue
                top = imp.module.split(".", 1)[0]
                target = mod_to_file.get(imp.module)
                if not target and imp.names:
                    for nm in imp.names:
                        cand = f"{imp.module}.{nm}"
                        if cand in mod_to_file:
                            target = mod_to_file[cand]
                            break
                if target:
                    same_repo += 1
                    file_adj[fp].add(target)
                elif top in all_top_pkgs and top in mod_to_file:
                    same_repo += 1
                    file_adj[fp].add(mod_to_file[top])
                elif top in PYTHON_STDLIB:
                    stdlib += 1
                else:
                    ext_total += 1
                    ext_counter[top] += 1

    max_depth = _compute_dag_max_depth(file_adj)
    return (
        provided_pkgs,
        has_manifest,
        len(py_files),
        total_tokens,
        same_repo,
        stdlib,
        ext_total,
        unresolved_local,
        ext_counter,
        max_depth,
    )


def _analyze_rust_repo(
    files: list[dict[str, Any]],
) -> tuple[list[str], bool, int, int, int, int, int, int, collections.Counter[str], int]:
    rs_files = [
        f
        for f in files
        if (f.get("file_path") or "").endswith(".rs") and not bool(f.get("is_vendor"))
    ]
    if not rs_files:
        return [], False, 0, 0, 0, 0, 0, 0, collections.Counter(), 0

    has_manifest = False
    provided_crates: list[str] = []
    for f in files:
        fp = f.get("file_path") or ""
        if PurePosixPath(fp).name == "Cargo.toml":
            has_manifest = True
            cinfo = parse_cargo_toml(f.get("content") or "")
            if cinfo.crate_name:
                provided_crates.append(cinfo.crate_name)
    provided_crates = list(dict.fromkeys(provided_crates))
    local_crate_set = set(provided_crates)

    total_tokens = 0
    same_repo = 0
    stdlib = 0
    ext_total = 0
    ext_counter: collections.Counter[str] = collections.Counter()
    rs_paths = {f.get("file_path") or "" for f in rs_files}
    file_adj: dict[str, set[str]] = {p: set() for p in rs_paths}

    for f in rs_files:
        fp = f.get("file_path") or ""
        total_tokens += estimate_tokens(int(f.get("size_bytes") or len(f.get("content") or "")))
        rinfo = parse_rust_file(f.get("content") or "")
        stdlib += len(rinfo.stdlib_refs)
        parent = str(PurePosixPath(fp).parent)
        parent = "" if parent == "." else parent
        for lref in rinfo.local_refs:
            same_repo += 1
            if lref.startswith("mod:"):
                mname = lref[4:]
                for cand in (
                    f"{parent}/{mname}.rs" if parent else f"{mname}.rs",
                    f"{parent}/{mname}/mod.rs" if parent else f"{mname}/mod.rs",
                ):
                    if cand in rs_paths:
                        file_adj[fp].add(cand)
                        break
        for crate in rinfo.external_crates:
            if crate in local_crate_set:
                same_repo += 1
            else:
                ext_total += 1
                ext_counter[crate] += 1

    max_depth = _compute_dag_max_depth(file_adj)
    return (
        provided_crates,
        has_manifest,
        len(rs_files),
        total_tokens,
        same_repo,
        stdlib,
        ext_total,
        0,
        ext_counter,
        max_depth,
    )


def _resolve_js_relative(cur_file: str, rel_spec: str, all_paths: set[str]) -> str | None:
    cur_dir = PurePosixPath(cur_file).parent
    joined = PurePosixPath(os.path.normpath(str(cur_dir / rel_spec)))
    base = str(joined).lstrip("./")
    if base in all_paths:
        return base
    for ext in JSTS_EXTS:
        if base + ext in all_paths:
            return base + ext
        if f"{base}/index{ext}" in all_paths:
            return f"{base}/index{ext}"
    return None


def _analyze_jsts_repo(
    files: list[dict[str, Any]],
) -> tuple[list[str], bool, int, int, int, int, int, int, collections.Counter[str], int]:
    js_files = [
        f
        for f in files
        if (
            (f.get("language") in JSTS_LANGS or (f.get("file_path") or "").endswith(JSTS_EXTS))
            and not bool(f.get("is_vendor"))
            and "node_modules/" not in (f.get("file_path") or "")
        )
    ]
    if not js_files:
        return [], False, 0, 0, 0, 0, 0, 0, collections.Counter(), 0

    has_manifest = False
    provided_pkgs: list[str] = []
    for f in files:
        fp = f.get("file_path") or ""
        if PurePosixPath(fp).name == "package.json" and "node_modules/" not in fp:
            has_manifest = True
            pinfo = parse_package_json(f.get("content") or "")
            if pinfo.package_name:
                provided_pkgs.append(pinfo.package_name)
    provided_pkgs = list(dict.fromkeys(provided_pkgs))
    local_pkg_set = set(provided_pkgs)

    all_paths = {f.get("file_path") or "" for f in js_files}
    file_adj: dict[str, set[str]] = {p: set() for p in all_paths}
    total_tokens = 0
    same_repo = 0
    stdlib = 0
    ext_total = 0
    unresolved_local = 0
    ext_counter: collections.Counter[str] = collections.Counter()

    for f in js_files:
        fp = f.get("file_path") or ""
        total_tokens += estimate_tokens(int(f.get("size_bytes") or len(f.get("content") or "")))
        jinfo = parse_jsts_file(f.get("content") or "")
        stdlib += len(jinfo.stdlib_imports)
        for rel in jinfo.relative_imports:
            target = _resolve_js_relative(fp, rel, all_paths)
            if target:
                same_repo += 1
                file_adj[fp].add(target)
            else:
                unresolved_local += 1
        for pkg in jinfo.package_imports:
            if pkg in local_pkg_set:
                same_repo += 1
            else:
                ext_total += 1
                ext_counter[pkg] += 1

    max_depth = _compute_dag_max_depth(file_adj)
    return (
        provided_pkgs,
        has_manifest,
        len(js_files),
        total_tokens,
        same_repo,
        stdlib,
        ext_total,
        unresolved_local,
        ext_counter,
        max_depth,
    )


def process_shard(shard_idx: int, shard_s3_path: str, nonperm_edge_stride: int) -> dict[str, Any]:
    fs, _ = filesystem_for("s3://" + shard_s3_path)
    providers_rows: list[dict[str, Any]] = []
    edges_rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "shards": 1,
        "repos": 0,
        "repos_with_any_permissive": 0,
        "repos_all_permissive": 0,
        "files_dedup": 0,
        "files_permissive_pass": 0,
        "license_type_counts": collections.Counter(),
        "license_label_counts": collections.Counter(),
        "target_lang_files_all": collections.Counter(),
        "target_lang_files_permissive": collections.Counter(),
    }

    keep_nonperm_edges = (shard_idx % nonperm_edge_stride) == 0

    with fs.open(shard_s3_path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for batch in pf.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                stats["repos"] += 1
                repo_id = int(row.get("repo_id") or 0)
                repo_path = str(row.get("repo_path") or "")
                commit_id = str(row.get("commit_id") or "")
                gh = row.get("github_metadata") or {}
                stars = int(gh.get("stars") or 0)
                is_fork = bool(gh.get("is_fork") or False)

                files = deduplicate_files(row.get("files") or [])
                stats["files_dedup"] += len(files)

                perm_files: list[dict[str, Any]] = []
                for f in files:
                    lt = str(f.get("license_type") or "NONE")
                    stats["license_type_counts"][lt] += 1
                    allowed, label = classify_file_license(f)
                    stats["license_label_counts"][label] += 1

                    lang = str(f.get("language") or "")
                    if lang in ("Go", "Rust", "Python"):
                        stats["target_lang_files_all"][lang] += 1
                    elif lang in JSTS_LANGS:
                        stats["target_lang_files_all"]["JS/TS"] += 1

                    if allowed:
                        stats["files_permissive_pass"] += 1
                        perm_files.append(f)
                        if lang in ("Go", "Rust", "Python"):
                            stats["target_lang_files_permissive"][lang] += 1
                        elif lang in JSTS_LANGS:
                            stats["target_lang_files_permissive"]["JS/TS"] += 1

                is_perm_repo = bool(perm_files)
                if is_perm_repo:
                    stats["repos_with_any_permissive"] += 1
                    if len(perm_files) == len(files):
                        stats["repos_all_permissive"] += 1

                # For non-permissive repos on non-edge-sampled shards, only index manifest providers
                # (keeps full 100% provider table while skipping unnecessary import parsing).
                active_files = perm_files if is_perm_repo else files

                for lang_name, analyzer in (
                    ("Go", lambda fs_list: _analyze_go_repo(fs_list, repo_path)),
                    ("Python", _analyze_python_repo),
                    ("Rust", _analyze_rust_repo),
                    ("JS/TS", _analyze_jsts_repo),
                ):
                    (
                        provided_pkgs,
                        has_manifest,
                        n_files,
                        tot_toks,
                        same_repo,
                        stdlib,
                        ext_total,
                        unres_local,
                        ext_counter,
                        max_depth,
                    ) = analyzer(active_files)
                    if n_files == 0:
                        continue

                    # Keep ALL permissive providers, and manifest-backed non-permissive providers
                    if is_perm_repo or has_manifest:
                        for pkg in provided_pkgs:
                            providers_rows.append(
                                {
                                    "lang": lang_name,
                                    "pkg_name": pkg,
                                    "repo_id": repo_id,
                                    "repo_path": repo_path,
                                    "commit_id": commit_id,
                                    "shard_idx": shard_idx,
                                    "stars": stars,
                                    "is_fork": is_fork,
                                    "is_permissive": is_perm_repo,
                                    "has_manifest": has_manifest,
                                    "num_files": n_files,
                                    "total_tokens": tot_toks,
                                }
                            )

                    # Keep ALL permissive repo_edges; sample non-permissive repo_edges by nonperm_edge_stride
                    if is_perm_repo or keep_nonperm_edges:
                        ext_items = ext_counter.most_common()
                        edges_rows.append(
                            {
                                "lang": lang_name,
                                "repo_id": repo_id,
                                "repo_path": repo_path,
                                "commit_id": commit_id,
                                "shard_idx": shard_idx,
                                "stars": stars,
                                "is_fork": is_fork,
                                "is_permissive": is_perm_repo,
                                "num_files": n_files,
                                "total_tokens": tot_toks,
                                "same_repo_imports": same_repo,
                                "stdlib_imports": stdlib,
                                "external_imports_total": ext_total,
                                "unresolved_local_imports": unres_local,
                                "intra_repo_max_depth": max_depth,
                                "external_pkgs": [k for k, _ in ext_items],
                                "external_pkg_counts": [int(v) for _, v in ext_items],
                            }
                        )

    return {
        "providers": providers_rows,
        "edges": edges_rows,
        "stats": {
            k: (dict(v) if isinstance(v, collections.Counter) else v)
            for k, v in stats.items()
        },
    }


def _merge_stats(dst: dict[str, Any], src: dict[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, dict):
            cur = dst.setdefault(k, {})
            for sub_k, sub_v in v.items():
                cur[sub_k] = cur.get(sub_k, 0) + sub_v
        else:
            dst[k] = dst.get(k, 0) + v


def _get_task_identity() -> tuple[int, int]:
    raw_id = os.environ.get("IRIS_TASK_ID", "")
    num_tasks = int(os.environ.get("IRIS_NUM_TASKS", "1"))
    if raw_id:
        tail = raw_id.rsplit("/", 1)[-1].split(":")[0]
        try:
            return int(tail), max(1, num_tasks)
        except ValueError:
            pass
    return 0, max(1, num_tasks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-url", default="s3://marin-us-east-02a/marin/raw/stack-v3_a7711e3a")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--shard-step", type=int, default=1, help="Take every Nth shard (1 = full corpus)")
    parser.add_argument(
        "--nonperm-edge-stride",
        type=int,
        default=20,
        help="Keep non-permissive repo_edges on every Kth shard (permissive repo_edges always 100%% kept)",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.time()
    task_idx, num_tasks = _get_task_identity()
    print(
        f"Starting census_extract task {task_idx}/{num_tasks}, "
        f"shard_step={args.shard_step}, nonperm_edge_stride={args.nonperm_edge_stride}, workers={args.workers}",
        flush=True,
    )

    fs, base_path = filesystem_for(args.raw_url)
    data_dir = f"{base_path.rstrip('/')}/data"
    all_entries = sorted(
        [e["name"] for e in fs.ls(data_dir, detail=True) if e["name"].endswith(".parquet")]
    )
    selected = [(i, p) for i, p in enumerate(all_entries) if i % args.shard_step == 0]
    my_shards = [item for pos, item in enumerate(selected) if pos % num_tasks == task_idx]
    print(f"Total shards={len(all_entries)}, selected={len(selected)}, assigned_to_this_task={len(my_shards)}", flush=True)

    out_prefix = args.output_prefix.rstrip("/")
    out_fs, out_base = filesystem_for(out_prefix)

    buf_providers: list[dict[str, Any]] = []
    buf_edges: list[dict[str, Any]] = []
    chunk_idx = 0
    total_prov = 0
    total_edges = 0
    merged_stats: dict[str, Any] = {
        "total_corpus_shards": len(all_entries),
        "selected_shards": len(selected),
        "nonperm_edge_stride": args.nonperm_edge_stride,
    }

    def _flush() -> None:
        nonlocal chunk_idx, total_prov, total_edges
        if buf_providers:
            pt = pa.Table.from_pylist(buf_providers, schema=PROVIDERS_SCHEMA)
            with out_fs.open(f"{out_base}/providers/part-{task_idx:04d}-{chunk_idx:03d}.parquet", "wb") as fh:
                pq.write_table(pt, fh, compression="zstd")
            total_prov += len(buf_providers)
            buf_providers.clear()
        if buf_edges:
            et = pa.Table.from_pylist(buf_edges, schema=REPO_EDGES_SCHEMA)
            with out_fs.open(f"{out_base}/repo_edges/part-{task_idx:04d}-{chunk_idx:03d}.parquet", "wb") as fh:
                pq.write_table(et, fh, compression="zstd")
            total_edges += len(buf_edges)
            buf_edges.clear()
        chunk_idx += 1

    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futs = {pool.submit(process_shard, idx, path, args.nonperm_edge_stride): idx for idx, path in my_shards}
        done = 0
        for fut in as_completed(futs):
            res = fut.result()
            buf_providers.extend(res["providers"])
            buf_edges.extend(res["edges"])
            _merge_stats(merged_stats, res["stats"])
            done += 1
            if done % 32 == 0:
                _flush()
            if done % 16 == 0 or done == len(my_shards):
                print(
                    f"[task {task_idx}] {done}/{len(my_shards)} shards done "
                    f"({time.time() - t0:.1f}s), total_prov={total_prov + len(buf_providers)}, "
                    f"total_edges={total_edges + len(buf_edges)}",
                    flush=True,
                )

    _flush()

    merged_stats["elapsed_sec"] = round(time.time() - t0, 2)
    merged_stats["task_idx"] = task_idx
    merged_stats["num_tasks"] = num_tasks
    with out_fs.open(f"{out_base}/stats/part-{task_idx:04d}.json", "wb") as fh:
        fh.write(json.dumps(merged_stats, indent=2).encode("utf-8"))

    print(f"[task {task_idx}] DONE in {time.time() - t0:.1f}s. Wrote outputs to {out_prefix}", flush=True)


if __name__ == "__main__":
    main()
