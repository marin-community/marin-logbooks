#!/usr/bin/env python3
"""Stage 3 of production build: distributed 4-language cross-repo context builder (64k-256k, ~20-30B tokens)."""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from crossrepo.builder import (
    JSTS_EXTS,
    BuiltContext,
    ParsedRepo,
    build_dependency_context,
    build_parsed_repo,
)
from crossrepo.licenses import LicensePolicy

LANGS = ("Python", "JS/TS", "Go", "Rust")
LANG_SHARES: dict[str, float] = {
    "Python": 0.35,
    "JS/TS": 0.30,
    "Go": 0.20,
    "Rust": 0.15,
}
BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("64k-128k", 65_536, 131_072),
    ("128k-256k", 131_072, 262_144),
)

PROD_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("text", pa.string()),
        pa.field("source", pa.string()),
        pa.field("language", pa.string()),
        pa.field("length_bucket", pa.string()),
        pa.field("est_tokens", pa.int64()),
        pa.field("root_repo_id", pa.int64()),
        pa.field("root_repo_path", pa.string()),
        pa.field("root_commit_id", pa.string()),
        pa.field("root_file_path", pa.string()),
        pa.field("dependency_depth", pa.int32()),
        pa.field("num_repos", pa.int32()),
        pa.field("num_files", pa.int32()),
        pa.field("cross_repo_tokens", pa.int64()),
        pa.field("cross_repo_token_fraction", pa.float64()),
        pa.field("included_repos_json", pa.string()),
        pa.field("included_files_json", pa.string()),
        pa.field("serialization_format", pa.string()),
    ]
)


class CompositeRepoProvider:
    """Serves hot upstream repos from RAM plus the currently streaming root repo."""

    def __init__(self, hot_repos: dict[tuple[int, str], ParsedRepo]) -> None:
        self._hot = hot_repos
        self._cur_key: tuple[int, str] | None = None
        self._cur_repo: ParsedRepo | None = None

    def set_current(self, repo: ParsedRepo) -> None:
        self._cur_key = (repo.repo_id, repo.language)
        self._cur_repo = repo

    def get_repo(self, repo_id: int, language: str) -> ParsedRepo | None:
        key = (repo_id, language)
        if key == self._cur_key:
            return self._cur_repo
        return self._hot.get(key)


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


def _iter_safe_batches(pf: pq.ParquetFile, columns: list[str], batch_size: int = 64):
    """Yield RecordBatches row-group by row-group, skipping any pathological >2GiB nested row group."""
    for rg_idx in range(pf.num_row_groups):
        try:
            yield from pf.iter_batches(batch_size=batch_size, row_groups=[rg_idx], columns=columns)
        except pa.ArrowNotImplementedError:
            continue


def _detect_repo_languages(files: list[dict[str, Any]]) -> set[str]:
    found: set[str] = set()
    for f in files:
        if bool(f.get("is_vendor")):
            continue
        fp = f.get("file_path") or ""
        if fp.endswith(".py"):
            found.add("Python")
        elif fp.endswith(".go") and not fp.endswith("_test.go"):
            found.add("Go")
        elif fp.endswith(".rs"):
            found.add("Rust")
        elif fp.endswith(JSTS_EXTS) and "node_modules/" not in fp:
            found.add("JS/TS")
        if len(found) == 4:
            break
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-prefix", required=True)
    parser.add_argument("--hot-deps-prefix", required=True)
    parser.add_argument("--raw-url", default="s3://marin-us-east-02a/marin/raw/stack-v3_a7711e3a")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--source-name", default="crossrepo-stack-v3-prod-v1")
    parser.add_argument(
        "--target-tokens-per-replica",
        type=int,
        default=580_000_000,
        help="Target emitted tokens per replica (~580M x 48 = ~27.8B total)",
    )
    parser.add_argument("--max-cross-file-uses", type=int, default=25)
    parser.add_argument("--flush-every", type=int, default=150)
    parser.add_argument("--max-shards-per-replica", type=int, default=0, help="0 = all assigned shards")
    args = parser.parse_args()

    t0 = time.time()
    task_idx, num_tasks = _get_task_identity()
    print(
        f"[task {task_idx}/{num_tasks}] Starting prod_build_contexts: "
        f"target_tokens={args.target_tokens_per_replica:,}, max_cross_file_uses={args.max_cross_file_uses}",
        flush=True,
    )

    # 1. Load canonical pkg map (already filtered to hot upstream repos)
    idx_fs, idx_base = filesystem_for(args.index_prefix.rstrip("/"))
    with idx_fs.open(f"{idx_base}/canonical_pkg_map.parquet", "rb") as fh:
        pkg_tbl = pq.read_table(fh)
    pkg_map: dict[str, dict[str, int]] = {l: {} for l in LANGS}
    cols = pkg_tbl.to_pydict()
    for i in range(pkg_tbl.num_rows):
        lang = cols["lang"][i]
        if lang in pkg_map:
            pkg_map[lang][cols["pkg_name"][i]] = int(cols["repo_id"][i])
    del pkg_tbl, cols
    print(
        f"[task {task_idx}] Loaded pkg_map: " + ", ".join(f"{l}={len(pkg_map[l])}" for l in LANGS),
        flush=True,
    )

    # 2. Load pre-extracted hot upstream repos into RAM
    hot_fs, hot_base = filesystem_for(args.hot_deps_prefix.rstrip("/"))
    hot_parts = sorted([e for e in hot_fs.ls(hot_base, detail=False) if e.endswith(".parquet")])
    hot_repos: dict[tuple[int, str], ParsedRepo] = {}
    for hp in hot_parts:
        with hot_fs.open(hp, "rb") as fh:
            htbl = pq.read_table(fh)
        for row in htbl.to_pylist():
            lang = row["lang"]
            parsed = build_parsed_repo(row, lang, license_policy=LicensePolicy.STACK_V3_PRETRAINING, eager_parse=False)
            if parsed is not None:
                hot_repos[(parsed.repo_id, lang)] = parsed
    print(
        f"[task {task_idx}] Loaded {len(hot_repos)} parsed hot upstream repos from {len(hot_parts)} parts "
        f"({time.time() - t0:.1f}s)",
        flush=True,
    )

    provider = CompositeRepoProvider(hot_repos)

    # 3. Compute per-(language, bucket) token quotas for this replica
    #    50% 64k-128k, 50% 128k-256k
    quotas: dict[tuple[str, str], int] = {}
    for lang in LANGS:
        lang_tok = int(args.target_tokens_per_replica * LANG_SHARES[lang])
        quotas[(lang, "64k-128k")] = lang_tok // 2
        quotas[(lang, "128k-256k")] = lang_tok - (lang_tok // 2)

    emitted_tokens: dict[tuple[str, str], int] = {k: 0 for k in quotas}
    emitted_counts: dict[tuple[str, str], int] = {k: 0 for k in quotas}

    def _total_emitted_tokens() -> int:
        return sum(emitted_tokens.values())

    def _lang_needs_more(lang: str) -> bool:
        return (
            emitted_tokens[(lang, "64k-128k")] < quotas[(lang, "64k-128k")]
            or emitted_tokens[(lang, "128k-256k")] < quotas[(lang, "128k-256k")]
        )

    # 4. Prepare output writers and streaming shard list
    out_prefix = args.output_prefix.rstrip("/")
    out_fs, out_base = filesystem_for(out_prefix)

    buffers: dict[str, list[dict[str, Any]]] = {"64k-128k": [], "128k-256k": []}
    chunk_counters: dict[str, int] = {"64k-128k": 0, "128k-256k": 0}

    def _flush_bucket(bucket: str) -> None:
        rows = buffers[bucket]
        if not rows:
            return
        cidx = chunk_counters[bucket]
        chunk_counters[bucket] += 1
        tbl = pa.Table.from_pylist(rows, schema=PROD_SCHEMA)
        out_path = f"{out_base}/data/{bucket}/part-{task_idx:04d}-{cidx:04d}.parquet"
        with out_fs.open(out_path, "wb") as fh:
            pq.write_table(tbl, fh, compression="zstd")
        rows.clear()

    raw_fs, raw_base = filesystem_for(args.raw_url)
    all_shards = sorted(
        [e["name"] for e in raw_fs.ls(f"{raw_base.rstrip('/')}/data", detail=True) if e["name"].endswith(".parquet")]
    )
    my_shards = [(idx, p) for idx, p in enumerate(all_shards) if idx % num_tasks == task_idx]
    if args.max_shards_per_replica > 0:
        my_shards = my_shards[: args.max_shards_per_replica]

    # Dedup & repetition tracking per language
    seen_csets: dict[str, collections.deque[frozenset[str]]] = {
        l: collections.deque(maxlen=600) for l in LANGS
    }
    cross_file_uses: dict[str, int] = collections.Counter()
    dedup_rejected = 0
    shards_scanned = 0
    repos_scanned = 0
    sum_depth = 0
    sum_repos = 0
    sum_files = 0
    sum_xrepo_frac = 0.0
    license_counts: collections.Counter[str] = collections.Counter()

    # 5. Stream sequentially through assigned Stack v3 shards
    for shard_idx, shard_path in my_shards:
        if _total_emitted_tokens() >= args.target_tokens_per_replica:
            break
        shards_scanned += 1
        with raw_fs.open(shard_path, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for batch in _iter_safe_batches(
                pf, ["repo_id", "repo_path", "commit_id", "github_metadata", "files"], batch_size=64
            ):
                if _total_emitted_tokens() >= args.target_tokens_per_replica:
                    break
                for row in batch.to_pylist():
                    repos_scanned += 1
                    gh = row.get("github_metadata") or {}
                    if bool(gh.get("is_fork")):
                        continue
                    files = row.get("files") or []
                    if len(files) < 2:
                        continue
                    langs_present = _detect_repo_languages(files)
                    for lang in langs_present:
                        if not _lang_needs_more(lang):
                            continue
                        parsed = build_parsed_repo(row, lang, license_policy=LicensePolicy.STACK_V3_PRETRAINING, eager_parse=False)
                        if parsed is None or len(parsed.files_by_path) < 1:
                            continue
                        provider.set_current(parsed)

                        # Pick up to 2 largest non-trivial root files in this repo for high repo diversity
                        cand_files = sorted(
                            parsed.files_by_path.keys(),
                            key=lambda fp: parsed.files_by_path[fp].est_tokens,
                            reverse=True,
                        )[:2]

                        for f_idx, root_fp in enumerate(cand_files):
                            unfilled = [
                                (b, lo, hi)
                                for b, lo, hi in BUCKETS
                                if emitted_tokens[(lang, b)] < quotas[(lang, b)]
                            ]
                            if not unfilled:
                                break
                            target_b, target_lo, target_hi = unfilled[(repos_scanned + f_idx) % len(unfilled)]
                            ctx: BuiltContext | None = build_dependency_context(
                                root_repo_id=parsed.repo_id,
                                root_file_path=root_fp,
                                language=lang,
                                pkg_to_repo=pkg_map[lang],
                                provider=provider,
                                max_tokens=target_hi - 1024,
                                max_depth=12,
                                max_files=350,
                                cross_file_use_counts=cross_file_uses,
                                max_cross_file_uses=args.max_cross_file_uses,
                            )
                            if ctx is None or ctx.num_repos < 2:
                                continue
                            b = ctx.length_bucket
                            if b not in ("64k-128k", "128k-256k"):
                                continue
                            if emitted_tokens[(lang, b)] >= quotas[(lang, b)]:
                                continue

                            # Context-level dedup (Jaccard > 0.50 against recent contexts of same language)
                            cset = frozenset(ctx.content_ids)
                            is_dup = False
                            for prev in seen_csets[lang]:
                                inter = len(cset & prev)
                                if inter > 0 and (inter / len(cset | prev)) > 0.50:
                                    is_dup = True
                                    break
                            if is_dup:
                                dedup_rejected += 1
                                continue

                            seen_csets[lang].append(cset)
                            for fm in ctx.included_files:
                                license_counts[fm["license"]] += 1
                                if fm["is_cross_repo"]:
                                    cross_file_uses[fm["content_id"]] += 1

                            emitted_tokens[(lang, b)] += ctx.total_tokens
                            emitted_counts[(lang, b)] += 1
                            sum_depth += ctx.dependency_depth
                            sum_repos += ctx.num_repos
                            sum_files += ctx.num_files
                            sum_xrepo_frac += ctx.cross_repo_token_fraction

                            buffers[b].append(
                                {
                                    "id": ctx.context_id,
                                    "text": ctx.text,
                                    "source": args.source_name,
                                    "language": ctx.language,
                                    "length_bucket": b,
                                    "est_tokens": ctx.total_tokens,
                                    "root_repo_id": ctx.root_repo_id,
                                    "root_repo_path": ctx.root_repo_path,
                                    "root_commit_id": ctx.root_commit_id,
                                    "root_file_path": ctx.root_file_path,
                                    "dependency_depth": ctx.dependency_depth,
                                    "num_repos": ctx.num_repos,
                                    "num_files": ctx.num_files,
                                    "cross_repo_tokens": ctx.cross_repo_tokens,
                                    "cross_repo_token_fraction": ctx.cross_repo_token_fraction,
                                    "included_repos_json": json.dumps(ctx.included_repos),
                                    "included_files_json": json.dumps(ctx.included_files),
                                    "serialization_format": ctx.serialization_format,
                                }
                            )
                            if len(buffers[b]) >= args.flush_every:
                                _flush_bucket(b)

        if shards_scanned % 10 == 0 or _total_emitted_tokens() >= args.target_tokens_per_replica:
            tot_c = sum(emitted_counts.values())
            tot_t = _total_emitted_tokens()
            print(
                f"[task {task_idx}] shards={shards_scanned}/{len(my_shards)}, "
                f"emitted={tot_c} ({tot_t / 1e6:.1f}M/{args.target_tokens_per_replica / 1e6:.1f}M tok), "
                f"dedup_rej={dedup_rejected}, elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    _flush_bucket("64k-128k")
    _flush_bucket("128k-256k")

    tot_c = sum(emitted_counts.values())
    stats = {
        "task_idx": task_idx,
        "num_tasks": num_tasks,
        "elapsed_sec": round(time.time() - t0, 2),
        "shards_scanned": shards_scanned,
        "repos_scanned": repos_scanned,
        "total_contexts": tot_c,
        "total_tokens": _total_emitted_tokens(),
        "dedup_rejected": dedup_rejected,
        "unique_cross_files_used": len(cross_file_uses),
        "max_single_cross_file_uses": max(cross_file_uses.values()) if cross_file_uses else 0,
        "sum_depth": sum_depth,
        "sum_repos": sum_repos,
        "sum_files": sum_files,
        "sum_xrepo_frac": round(sum_xrepo_frac, 4),
        "by_lang_bucket_counts": {f"{l}:{b}": c for (l, b), c in emitted_counts.items()},
        "by_lang_bucket_tokens": {f"{l}:{b}": t for (l, b), t in emitted_tokens.items()},
        "license_counts": dict(license_counts),
        "chunks_written": chunk_counters,
    }
    with out_fs.open(f"{out_base}/stats/part-{task_idx:04d}.json", "wb") as fh:
        fh.write(json.dumps(stats, indent=2).encode("utf-8"))

    print(
        f"[task {task_idx}] DONE in {time.time() - t0:.1f}s: "
        f"{tot_c} contexts, {_total_emitted_tokens() / 1e6:.2f}M tokens",
        flush=True,
    )


if __name__ == "__main__":
    main()
