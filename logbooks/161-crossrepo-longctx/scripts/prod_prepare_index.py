#!/usr/bin/env python3
"""Stage 1 of production build: build canonical 4-language package map and select top hot upstream repos."""

from __future__ import annotations

import argparse
import collections
import json
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

LANGS = ("Python", "Go", "Rust", "JS/TS")

CANONICAL_PKG_SCHEMA = pa.schema(
    [
        pa.field("lang", pa.string()),
        pa.field("pkg_name", pa.string()),
        pa.field("repo_id", pa.int64()),
        pa.field("shard_idx", pa.int32()),
    ]
)

HOT_TARGETS_SCHEMA = pa.schema(
    [
        pa.field("lang", pa.string()),
        pa.field("repo_id", pa.int64()),
        pa.field("shard_idx", pa.int32()),
        pa.field("import_count", pa.int64()),
    ]
)


def _resolve_go_module(imp: str, go_pkg_map: dict[str, int]) -> int | None:
    if imp in go_pkg_map:
        return go_pkg_map[imp]
    parts = imp.split("/")
    for i in range(len(parts) - 1, 1, -1):
        prefix = "/".join(parts[:i])
        if prefix in go_pkg_map:
            return go_pkg_map[prefix]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census-prefix", required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--hot-python", type=int, default=1200)
    parser.add_argument("--hot-jsts", type=int, default=1200)
    parser.add_argument("--hot-go", type=int, default=800)
    parser.add_argument("--hot-rust", type=int, default=800)
    args = parser.parse_args()

    t0 = time.time()
    c_prefix = args.census_prefix.rstrip("/")
    c_fs, c_base = filesystem_for(c_prefix)

    # 1. Load all providers and count packages claimed per repo (to penalize vendored bundles)
    prov_files = sorted([e for e in c_fs.ls(f"{c_base}/providers", detail=False) if e.endswith(".parquet")])
    repo_pkg_count: collections.Counter[tuple[str, int]] = collections.Counter()
    repo_to_shard: dict[int, int] = {}

    print(f"Pass 1a: counting packages per repo across {len(prov_files)} provider files...", flush=True)
    for idx, pf_path in enumerate(prov_files):
        with c_fs.open(pf_path, "rb") as fh:
            tbl = pq.read_table(fh, columns=["lang", "repo_id", "shard_idx"])
        cols = tbl.to_pydict()
        for i in range(tbl.num_rows):
            lang = cols["lang"][i]
            if lang not in LANGS:
                continue
            rid = int(cols["repo_id"][i])
            repo_pkg_count[(lang, rid)] += 1
            repo_to_shard[rid] = int(cols["shard_idx"][i])
        if (idx + 1) % 100 == 0 or (idx + 1) == len(prov_files):
            print(f"  pass 1a: {idx + 1}/{len(prov_files)} ({time.time() - t0:.1f}s)", flush=True)

    print("Pass 1b: selecting canonical repo per (lang, pkg_name)...", flush=True)
    best_prov: dict[str, dict[str, tuple[tuple[int, ...], int]]] = {l: {} for l in LANGS}
    for idx, pf_path in enumerate(prov_files):
        with c_fs.open(pf_path, "rb") as fh:
            tbl = pq.read_table(
                fh,
                columns=[
                    "lang",
                    "pkg_name",
                    "repo_id",
                    "repo_path",
                    "stars",
                    "is_fork",
                    "is_permissive",
                    "has_manifest",
                    "total_tokens",
                ],
            )
        cols = tbl.to_pydict()
        for i in range(tbl.num_rows):
            lang = cols["lang"][i]
            if lang not in LANGS:
                continue
            pkg = cols["pkg_name"][i]
            rid = int(cols["repo_id"][i])
            rpath = str(cols["repo_path"][i] or "")
            n_claimed = repo_pkg_count[(lang, rid)]
            not_bundle = 1 if n_claimed <= 5 else 0
            repo_tail = rpath.lower().rsplit("/", 1)[-1].replace("-", "_")
            pkg_norm = pkg.lower().rsplit("/", 1)[-1].replace("-", "_")
            name_match = 1 if (pkg_norm and (pkg_norm == repo_tail or pkg_norm in rpath.lower())) else 0
            rank = (
                not_bundle,
                name_match,
                0 if bool(cols["is_fork"][i]) else 1,
                int(cols["stars"][i]),
                1 if bool(cols["has_manifest"][i]) else 0,
                1 if bool(cols["is_permissive"][i]) else 0,
                min(5_000_000, int(cols["total_tokens"][i])),
            )
            cur = best_prov[lang].get(pkg)
            if cur is None or rank > cur[0]:
                best_prov[lang][pkg] = (rank, rid)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(prov_files):
            print(f"  pass 1b: {idx + 1}/{len(prov_files)} ({time.time() - t0:.1f}s)", flush=True)

    pkg_map: dict[str, dict[str, int]] = {
        lang: {pkg: val[1] for pkg, val in d.items()} for lang, d in best_prov.items()
    }
    del best_prov, repo_pkg_count

    for lang in LANGS:
        print(f"Canonical pkg map [{lang}]: {len(pkg_map[lang]):,} packages", flush=True)

    # 2. Count import popularity across repo_edges to pick top hot upstream repos per language
    edge_files = sorted([e for e in c_fs.ls(f"{c_base}/repo_edges", detail=False) if e.endswith(".parquet")])
    dep_popularity: dict[str, collections.Counter[int]] = {l: collections.Counter() for l in LANGS}
    print(f"Pass 2: ranking upstream dependency popularity across {len(edge_files)} edge files...", flush=True)
    for idx, ef_path in enumerate(edge_files):
        with c_fs.open(ef_path, "rb") as fh:
            tbl = pq.read_table(fh, columns=["lang", "repo_id", "external_pkgs", "external_pkg_counts"])
        cols = tbl.to_pydict()
        for i in range(tbl.num_rows):
            lang = cols["lang"][i]
            if lang not in LANGS:
                continue
            rid = int(cols["repo_id"][i])
            p_map = pkg_map[lang]
            for pkg, cnt in zip(cols["external_pkgs"][i] or [], cols["external_pkg_counts"][i] or []):
                t_rid = _resolve_go_module(pkg, p_map) if lang == "Go" else p_map.get(pkg)
                if t_rid is not None and t_rid != rid:
                    dep_popularity[lang][t_rid] += int(cnt)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(edge_files):
            print(f"  pass 2: {idx + 1}/{len(edge_files)} ({time.time() - t0:.1f}s)", flush=True)

    hot_limits = {
        "Python": args.hot_python,
        "JS/TS": args.hot_jsts,
        "Go": args.hot_go,
        "Rust": args.hot_rust,
    }

    hot_rows: list[dict[str, Any]] = []
    hot_sets: dict[str, set[int]] = {l: set() for l in LANGS}
    for lang in LANGS:
        for rid, cnt in dep_popularity[lang].most_common(hot_limits[lang]):
            sh = repo_to_shard.get(rid)
            if sh is not None:
                hot_sets[lang].add(rid)
                hot_rows.append({"lang": lang, "repo_id": rid, "shard_idx": sh, "import_count": cnt})
        print(f"Selected {len(hot_sets[lang])} hot upstream repos for {lang}", flush=True)

    # Save canonical pkg map filtered to hot upstream repos (compact & zero-miss at build time!)
    pkg_rows: list[dict[str, Any]] = []
    for lang in LANGS:
        hset = hot_sets[lang]
        for pkg, rid in pkg_map[lang].items():
            if rid in hset:
                sh = repo_to_shard.get(rid, -1)
                pkg_rows.append({"lang": lang, "pkg_name": pkg, "repo_id": rid, "shard_idx": sh})

    out_prefix = args.output_prefix.rstrip("/")
    out_fs, out_base = filesystem_for(out_prefix)

    with out_fs.open(f"{out_base}/canonical_pkg_map.parquet", "wb") as fh:
        pq.write_table(pa.Table.from_pylist(pkg_rows, schema=CANONICAL_PKG_SCHEMA), fh, compression="zstd")

    with out_fs.open(f"{out_base}/hot_dep_targets.parquet", "wb") as fh:
        pq.write_table(pa.Table.from_pylist(hot_rows, schema=HOT_TARGETS_SCHEMA), fh, compression="zstd")

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "hot_repos_by_lang": {l: len(hot_sets[l]) for l in LANGS},
        "hot_pkg_entries": len(pkg_rows),
        "unique_hot_shards": len({r["shard_idx"] for r in hot_rows}),
    }
    with out_fs.open(f"{out_base}/index_summary.json", "wb") as fh:
        fh.write(json.dumps(summary, indent=2).encode("utf-8"))

    print("=== PROD INDEX SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
