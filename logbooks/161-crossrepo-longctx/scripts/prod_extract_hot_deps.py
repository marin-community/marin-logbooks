#!/usr/bin/env python3
"""Stage 2 of production build: extract the 4,000 hot canonical upstream repos into compact Parquet parts."""

from __future__ import annotations

import argparse
import collections
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crossrepo.builder import _matches_language_ext
from crossrepo.licenses import LicensePolicy, classify_file_license

HOT_REPOS_SCHEMA = pa.schema(
    [
        pa.field("lang", pa.string()),
        pa.field("repo_id", pa.int64()),
        pa.field("repo_path", pa.string()),
        pa.field("commit_id", pa.string()),
        pa.field(
            "files",
            pa.list_(
                pa.struct(
                    [
                        pa.field("file_path", pa.string()),
                        pa.field("content_id", pa.string()),
                        pa.field("content", pa.string()),
                        pa.field("license_type", pa.string()),
                        pa.field("detected_licenses", pa.list_(pa.string())),
                        pa.field("is_vendor", pa.bool_()),
                    ]
                )
            ),
        ),
    ]
)

MAX_HOT_FILE_BYTES = 262_144  # Skip giant generated files > 256KB in hot upstream cache
MAX_HOT_REPO_FILES = 600  # Cap massive monorepo hot cache to first 600 non-vendor source files


def _extract_shard_worker(shard_path: str, wanted_pairs: list[tuple[int, str]]) -> list[dict[str, Any]]:
    wanted_by_rid: dict[int, set[str]] = collections.defaultdict(set)
    for rid, lang in wanted_pairs:
        wanted_by_rid[rid].add(lang)
    wanted_arr = pa.array(list(wanted_by_rid.keys()), type=pa.int64())

    local_fs, _ = filesystem_for("s3://" + shard_path)
    out: list[dict[str, Any]] = []
    with local_fs.open(shard_path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for rg_idx in range(pf.num_row_groups):
            try:
                batches = list(
                    pf.iter_batches(
                        batch_size=64,
                        row_groups=[rg_idx],
                        columns=["repo_id", "repo_path", "commit_id", "files"],
                    )
                )
            except pa.ArrowNotImplementedError:
                continue
            for batch in batches:
                mask = pc.is_in(batch.column("repo_id"), value_set=wanted_arr)
                if not pc.any(mask).as_py():
                    continue
                for row in batch.filter(mask).to_pylist():
                    rid = int(row.get("repo_id") or 0)
                    rpath = str(row.get("repo_path") or "")
                    cid = str(row.get("commit_id") or "")
                    if not cid:
                        continue
                    seen: dict[tuple[str, str], dict[str, Any]] = {}
                    for f in row.get("files") or []:
                        seen.setdefault((f.get("file_path") or "", f.get("content_id") or ""), f)
                    dedup = list(seen.values())

                    for lang in wanted_by_rid.get(rid, ()):
                        kept_files: list[dict[str, Any]] = []
                        for f in dedup:
                            fp = f.get("file_path") or ""
                            if bool(f.get("is_vendor")):
                                continue
                            is_manifest = (
                                (lang == "Go" and (fp == "go.mod" or fp.endswith("/go.mod")))
                                or (lang == "Rust" and fp.endswith("Cargo.toml"))
                            )
                            if not is_manifest and not _matches_language_ext(fp, lang):
                                continue
                            allowed, _ = classify_file_license(f, policy=LicensePolicy.STACK_V3_PRETRAINING)
                            if not allowed:
                                continue
                            content = f.get("content") or ""
                            if not content.strip() or len(content) > MAX_HOT_FILE_BYTES:
                                continue
                            kept_files.append(
                                {
                                    "file_path": fp,
                                    "content_id": str(f.get("content_id") or ""),
                                    "content": content,
                                    "license_type": str(f.get("license_type") or ""),
                                    "detected_licenses": list(f.get("detected_licenses") or []),
                                    "is_vendor": False,
                                }
                            )
                            if len(kept_files) >= MAX_HOT_REPO_FILES:
                                break
                        if kept_files:
                            out.append(
                                {
                                    "lang": lang,
                                    "repo_id": rid,
                                    "repo_path": rpath,
                                    "commit_id": cid,
                                    "files": kept_files,
                                }
                            )
    return out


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
    parser.add_argument("--index-prefix", required=True)
    parser.add_argument("--raw-url", default="s3://marin-us-east-02a/marin/raw/stack-v3_a7711e3a")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.time()
    task_idx, num_tasks = _get_task_identity()
    idx_fs, idx_base = filesystem_for(args.index_prefix.rstrip("/"))
    with idx_fs.open(f"{idx_base}/hot_dep_targets.parquet", "rb") as fh:
        tbl = pq.read_table(fh)

    shard_to_wanted: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
    for row in tbl.to_pylist():
        sh = int(row["shard_idx"])
        shard_to_wanted[sh].append((int(row["repo_id"]), row["lang"]))

    all_shards = sorted(shard_to_wanted.keys())
    my_shards = [sh for pos, sh in enumerate(all_shards) if pos % num_tasks == task_idx]
    print(f"[task {task_idx}/{num_tasks}] extracting hot deps from {len(my_shards)}/{len(all_shards)} shards", flush=True)

    raw_fs, raw_base = filesystem_for(args.raw_url)
    shard_paths = sorted(
        [e["name"] for e in raw_fs.ls(f"{raw_base.rstrip('/')}/data", detail=True) if e["name"].endswith(".parquet")]
    )

    rows_out: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futs = {
            pool.submit(_extract_shard_worker, shard_paths[sh], shard_to_wanted[sh]): sh
            for sh in my_shards
            if sh < len(shard_paths)
        }
        done = 0
        for fut in as_completed(futs):
            rows_out.extend(fut.result())
            done += 1
            if done % 25 == 0 or done == len(my_shards):
                print(
                    f"[task {task_idx}] {done}/{len(my_shards)} shards done, extracted={len(rows_out)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    out_fs, out_base = filesystem_for(args.output_prefix.rstrip("/"))
    out_tbl = pa.Table.from_pylist(rows_out, schema=HOT_REPOS_SCHEMA)
    with out_fs.open(f"{out_base}/part-{task_idx:04d}.parquet", "wb") as fh:
        pq.write_table(out_tbl, fh, compression="zstd")
    print(f"[task {task_idx}] DONE in {time.time() - t0:.1f}s, wrote {len(rows_out)} hot repos", flush=True)


if __name__ == "__main__":
    main()
