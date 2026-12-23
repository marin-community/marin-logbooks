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
    ("32k-64k", 32_768, 65_536),
    ("64k-128k", 65_536, 131_072),
    ("128k-256k", 131_072, 262_144),
)

# BPE-safe est_tokens bounds (real Marin BPE ~ 1.09x chars//4) so emitted contexts stay
# strictly inside their target real-BPE band without spilling across 65,536 or 262,144.
BPE_SAFE_BOUNDS: dict[str, tuple[int, int]] = {
    "32k-64k": (33_500, 56_500),
    "64k-128k": (65_536, 118_000),
    "128k-256k": (131_072, 225_000),
}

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


class JaccardDedupIndex:
    """Exact Jaccard > threshold deduplicator backed by an inverted index over content_ids."""

    def __init__(self, threshold: float = 0.50) -> None:
        self._threshold = threshold
        self._sizes: list[int] = []
        self._posting: dict[str, list[int]] = collections.defaultdict(list)

    def __len__(self) -> int:
        return len(self._sizes)

    def has_near_duplicate(self, cset: frozenset[str]) -> bool:
        n = len(cset)
        if n == 0 or not self._sizes:
            return False
        overlap: dict[int, int] = {}
        posting = self._posting
        for cid in cset:
            ids = posting.get(cid)
            if not ids:
                continue
            for idx in ids:
                overlap[idx] = overlap.get(idx, 0) + 1
        thresh = self._threshold
        sizes = self._sizes
        for idx, inter in overlap.items():
            union = n + sizes[idx] - inter
            if union > 0 and (inter / union) > thresh:
                return True
        return False

    def add(self, cset: frozenset[str]) -> None:
        idx = len(self._sizes)
        self._sizes.append(len(cset))
        posting = self._posting
        for cid in cset:
            posting[cid].append(idx)


def _load_prior_dedup_state(
    prior_prefixes_csv: str,
    task_idx: int,
) -> tuple[
    set[str],
    set[int],
    set[tuple[int, str, str]],
    dict[str, JaccardDedupIndex],
    collections.Counter[str],
    int,
]:
    """Load exact IDs, root repo IDs, root keys, content_id sets, and cross-file use counts from prior prod build(s)."""
    prior_ids: set[str] = set()
    prior_root_repo_ids: set[int] = set()
    prior_roots: set[tuple[int, str, str]] = set()
    prior_jaccard: dict[str, JaccardDedupIndex] = {l: JaccardDedupIndex(0.50) for l in LANGS}
    prior_cross_uses: collections.Counter[str] = collections.Counter()
    loaded_rows = 0

    part_prefix = f"part-{task_idx:04d}-"
    for raw_prefix in prior_prefixes_csv.split(","):
        prior_prefix = raw_prefix.strip().rstrip("/")
        if not prior_prefix:
            continue
        p_fs, p_base = filesystem_for(prior_prefix)
        for bucket, _, _ in BUCKETS:
            bdir = f"{p_base}/data/{bucket}"
            try:
                entries = sorted([e for e in p_fs.ls(bdir, detail=False) if e.endswith(".parquet")])
            except FileNotFoundError:
                continue
            for ep in entries:
                fname = ep.rsplit("/", 1)[-1]
                if not fname.startswith(part_prefix):
                    continue
                with p_fs.open(ep, "rb") as fh:
                    tbl = pq.read_table(
                        fh,
                        columns=["id", "language", "root_repo_id", "root_file_path", "included_files_json"],
                    )
                cols = tbl.to_pydict()
                for i in range(tbl.num_rows):
                    cid = str(cols["id"][i])
                    lang = str(cols["language"][i])
                    rid = int(cols["root_repo_id"][i])
                    rfp = str(cols["root_file_path"][i])
                    prior_ids.add(cid)
                    prior_root_repo_ids.add(rid)
                    prior_roots.add((rid, rfp, lang))
                    files_meta = json.loads(cols["included_files_json"][i])
                    cids = frozenset(str(fm["content_id"]) for fm in files_meta if fm.get("content_id"))
                    if lang in prior_jaccard and cids:
                        prior_jaccard[lang].add(cids)
                    for fm in files_meta:
                        if fm.get("is_cross_repo") and fm.get("content_id"):
                            prior_cross_uses[str(fm["content_id"])] += 1
                    loaded_rows += 1

    return prior_ids, prior_root_repo_ids, prior_roots, prior_jaccard, prior_cross_uses, loaded_rows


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
    parser.add_argument("--max-root-files-per-repo", type=int, default=2)
    parser.add_argument(
        "--lang-bucket-targets-json",
        default="",
        help='Optional JSON mapping "Lang:bucket" -> exact token target per replica',
    )
    parser.add_argument(
        "--dedup-against-prefix",
        default="",
        help="Optional comma-separated prior prod prefix(es) to deduplicate against",
    )
    parser.add_argument(
        "--exclude-prior-root-repos",
        action="store_true",
        help="Skip any root repo_id already used as a root repo in --dedup-against-prefix",
    )
    parser.add_argument(
        "--bpe-safe-bounds",
        action="store_true",
        help="Use BPE-safe est_tokens bounds so real tokenized lengths stay strictly inside target bands",
    )
    parser.add_argument(
        "--measure-with-marin-tokenizer",
        action="store_true",
        help="Measure exact token length with marin-community/marin-tokenizer and select strictly by (lo, hi]",
    )
    parser.add_argument(
        "--seed-cross-file-uses-from-prior",
        action="store_true",
        help="Seed cross_file_uses counter from prior build so hot files respect combined repetition cap",
    )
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

    marin_tok = None
    if args.measure_with_marin_tokenizer:
        from levanter.tokenizers import load_tokenizer

        marin_tok = load_tokenizer("marin-community/marin-tokenizer")
        print(f"[task {task_idx}] Loaded marin-community/marin-tokenizer ({time.time() - t0:.1f}s)", flush=True)

    # 3. Compute per-(language, bucket) token quotas for this replica
    quotas: dict[tuple[str, str], int] = {}
    if args.lang_bucket_targets_json:
        raw_targets = json.loads(args.lang_bucket_targets_json)
        for lang in LANGS:
            for b, _, _ in BUCKETS:
                quotas[(lang, b)] = int(raw_targets.get(f"{lang}:{b}", 0))
        effective_target_tokens = sum(quotas.values())
    else:
        for lang in LANGS:
            lang_tok = int(args.target_tokens_per_replica * LANG_SHARES[lang])
            quotas[(lang, "32k-64k")] = 0
            quotas[(lang, "64k-128k")] = lang_tok // 2
            quotas[(lang, "128k-256k")] = lang_tok - (lang_tok // 2)
        effective_target_tokens = args.target_tokens_per_replica

    print(
        f"[task {task_idx}] Effective target={effective_target_tokens:,} tok, quotas="
        + json.dumps({f"{l}:{b}": q for (l, b), q in quotas.items() if q > 0}),
        flush=True,
    )

    emitted_tokens: dict[tuple[str, str], int] = {k: 0 for k in quotas}
    emitted_counts: dict[tuple[str, str], int] = {k: 0 for k in quotas}

    def _total_emitted_tokens() -> int:
        return sum(emitted_tokens.values())

    def _lang_needs_more(lang: str) -> bool:
        return any(emitted_tokens[(lang, b)] < quotas[(lang, b)] for b, _, _ in BUCKETS)

    # 4. Prepare output writers and streaming shard list
    out_prefix = args.output_prefix.rstrip("/")
    out_fs, out_base = filesystem_for(out_prefix)

    buffers: dict[str, list[dict[str, Any]]] = {b: [] for b, _, _ in BUCKETS}
    chunk_counters: dict[str, int] = {b: 0 for b, _, _ in BUCKETS}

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
    prior_context_ids: set[str] = set()
    prior_root_repo_ids: set[int] = set()
    prior_root_keys: set[tuple[int, str, str]] = set()
    seen_jaccard: dict[str, JaccardDedupIndex] = {l: JaccardDedupIndex(0.50) for l in LANGS}
    prior_jaccard: dict[str, JaccardDedupIndex] = {l: JaccardDedupIndex(0.50) for l in LANGS}
    cross_file_uses: collections.Counter[str] = collections.Counter()
    prior_contexts_loaded = 0

    if args.dedup_against_prefix:
        (
            prior_context_ids,
            prior_root_repo_ids,
            prior_root_keys,
            prior_jaccard,
            prior_cross_uses,
            prior_contexts_loaded,
        ) = _load_prior_dedup_state(args.dedup_against_prefix, task_idx)
        if args.seed_cross_file_uses_from_prior:
            cross_file_uses.update(prior_cross_uses)
        print(
            f"[task {task_idx}] Loaded {prior_contexts_loaded} prior contexts ({len(prior_root_repo_ids)} root repos) "
            f"from {args.dedup_against_prefix} (seeded_cross_files={len(cross_file_uses)}, elapsed={time.time() - t0:.1f}s)",
            flush=True,
        )

    dedup_rejected = 0
    dedup_rejected_vs_prior = 0
    shards_scanned = 0
    repos_scanned = 0
    sum_depth = 0
    sum_repos = 0
    sum_files = 0
    sum_xrepo_frac = 0.0
    license_counts: collections.Counter[str] = collections.Counter()

    # 5. Stream sequentially through assigned Stack v3 shards
    for shard_idx, shard_path in my_shards:
        if _total_emitted_tokens() >= effective_target_tokens:
            break
        shards_scanned += 1
        with raw_fs.open(shard_path, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for batch in _iter_safe_batches(
                pf, ["repo_id", "repo_path", "commit_id", "github_metadata", "files"], batch_size=64
            ):
                if _total_emitted_tokens() >= effective_target_tokens:
                    break
                for row in batch.to_pylist():
                    repos_scanned += 1
                    if args.exclude_prior_root_repos and int(row.get("repo_id") or 0) in prior_root_repo_ids:
                        dedup_rejected_vs_prior += 1
                        continue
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

                        # Pick up to max_root_files_per_repo largest non-trivial root files for high repo diversity
                        cand_files = sorted(
                            parsed.files_by_path.keys(),
                            key=lambda fp: parsed.files_by_path[fp].est_tokens,
                            reverse=True,
                        )[: args.max_root_files_per_repo]

                        for f_idx, root_fp in enumerate(cand_files):
                            if (parsed.repo_id, root_fp, lang) in prior_root_keys:
                                dedup_rejected_vs_prior += 1
                                continue
                            unfilled = [
                                (b, lo, hi)
                                for b, lo, hi in BUCKETS
                                if emitted_tokens[(lang, b)] < quotas[(lang, b)]
                            ]
                            if not unfilled:
                                break
                            target_b, target_lo, target_hi = unfilled[(repos_scanned + f_idx) % len(unfilled)]
                            if marin_tok is not None:
                                build_max_tok = int(target_hi * 1.25)
                            elif args.bpe_safe_bounds:
                                build_max_tok = BPE_SAFE_BOUNDS[target_b][1] - 512
                            else:
                                build_max_tok = target_hi - 1024
                            ctx: BuiltContext | None = build_dependency_context(
                                root_repo_id=parsed.repo_id,
                                root_file_path=root_fp,
                                language=lang,
                                pkg_to_repo=pkg_map[lang],
                                provider=provider,
                                max_tokens=build_max_tok,
                                max_depth=12,
                                max_files=350,
                                cross_file_use_counts=cross_file_uses,
                                max_cross_file_uses=args.max_cross_file_uses,
                            )
                            if ctx is None or ctx.num_repos < 2:
                                continue
                            if ctx.context_id in prior_context_ids:
                                dedup_rejected_vs_prior += 1
                                continue

                            if marin_tok is not None:
                                # Fast prefilter before running BPE tokenizer
                                if ctx.total_tokens < int(target_lo * 0.65):
                                    continue
                                doc_tokens = len(marin_tok.encode(ctx.text, add_special_tokens=False))
                                b = ""
                                for bname, blo, bhi in BUCKETS:
                                    # 16-token margin inside (blo, bhi] absorbs any downstream BOS/EOS
                                    if (blo + 16) < doc_tokens <= (bhi - 16):
                                        b = bname
                                        break
                                if not b or b not in buffers:
                                    continue
                            else:
                                doc_tokens = ctx.total_tokens
                                b = ctx.length_bucket
                                if b not in buffers:
                                    continue
                                if args.bpe_safe_bounds:
                                    safe_lo, safe_hi = BPE_SAFE_BOUNDS[b]
                                    if not (safe_lo <= doc_tokens <= safe_hi):
                                        continue
                            if emitted_tokens[(lang, b)] >= quotas[(lang, b)]:
                                continue

                            # Exact Jaccard > 0.50 dedup against ALL prior build contexts + all emitted top-up contexts
                            cset = frozenset(ctx.content_ids)
                            if prior_jaccard[lang].has_near_duplicate(cset):
                                dedup_rejected_vs_prior += 1
                                continue
                            if seen_jaccard[lang].has_near_duplicate(cset):
                                dedup_rejected += 1
                                continue

                            seen_jaccard[lang].add(cset)
                            for fm in ctx.included_files:
                                license_counts[fm["license"]] += 1
                                if fm["is_cross_repo"]:
                                    cross_file_uses[fm["content_id"]] += 1

                            emitted_tokens[(lang, b)] += doc_tokens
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
                                    "est_tokens": doc_tokens,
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

        if shards_scanned % 10 == 0 or _total_emitted_tokens() >= effective_target_tokens:
            tot_c = sum(emitted_counts.values())
            tot_t = _total_emitted_tokens()
            print(
                f"[task {task_idx}] shards={shards_scanned}/{len(my_shards)}, "
                f"emitted={tot_c} ({tot_t / 1e6:.1f}M/{effective_target_tokens / 1e6:.1f}M tok), "
                f"dedup_rej={dedup_rejected}, dedup_prior={dedup_rejected_vs_prior}, elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

    for b, _, _ in BUCKETS:
        _flush_bucket(b)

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
        "dedup_rejected_vs_prior": dedup_rejected_vs_prior,
        "prior_contexts_loaded": prior_contexts_loaded,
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
