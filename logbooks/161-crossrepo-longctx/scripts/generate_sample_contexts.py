#!/usr/bin/env python3
"""Generate ~1,000 cross-repo Python & Go dependency-linked contexts (64k-1M) and a quality/dedup report.

Uses parallel shard pre-fetching over the full Stack v3 global package index so
context construction runs entirely in-memory with zero per-hop S3 latency.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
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

from crossrepo.builder import (
    BuiltContext,
    ParsedRepo,
    build_dependency_context,
    build_parsed_repo,
)
from crossrepo.licenses import LicensePolicy

OUTPUT_SCHEMA = pa.schema(
    [
        pa.field("context_id", pa.string()),
        pa.field("language", pa.string()),
        pa.field("root_repo_id", pa.int64()),
        pa.field("root_repo_path", pa.string()),
        pa.field("root_commit_id", pa.string()),
        pa.field("root_file_path", pa.string()),
        pa.field("text", pa.string()),
        pa.field("total_tokens", pa.int64()),
        pa.field("length_bucket", pa.string()),
        pa.field("dependency_depth", pa.int32()),
        pa.field("num_repos", pa.int32()),
        pa.field("num_files", pa.int32()),
        pa.field("cross_repo_tokens", pa.int64()),
        pa.field("cross_repo_token_fraction", pa.float64()),
        pa.field("root_doc_shingle_containment", pa.float64()),
        pa.field("included_repos_json", pa.string()),
        pa.field("included_files_json", pa.string()),
        pa.field("serialization_format", pa.string()),
    ]
)

TARGET_BUCKETS: tuple[tuple[str, int, int], ...] = (
    ("64k-128k", 65_536, 131_072),
    ("128k-256k", 131_072, 262_144),
    ("256k-1M", 262_144, 1_048_576),
    ("1M+", 1_048_576, 1_500_000),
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


def _line_shingles(text: str, k: int = 5) -> set[bytes]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < k:
        return {hashlib.blake2b("\n".join(lines).encode("utf-8"), digest_size=8).digest()} if lines else set()
    return {
        hashlib.blake2b("\n".join(lines[i : i + k]).encode("utf-8"), digest_size=8).digest()
        for i in range(0, len(lines) - k + 1, 2)
    }


class PreloadedRepoProvider:
    """In-memory provider populated by parallel shard prefetching."""

    def __init__(self, repos: dict[tuple[int, str], ParsedRepo]) -> None:
        self._repos = repos

    def get_repo(self, repo_id: int, language: str) -> ParsedRepo | None:
        return self._repos.get((repo_id, language))


def _read_one_shard_worker(
    shard_path: str,
    wanted_pairs: list[tuple[int, str]],
    license_policy_val: str,
) -> dict[tuple[int, str], ParsedRepo]:
    policy = LicensePolicy(license_policy_val)
    wanted_by_rid: dict[int, set[str]] = collections.defaultdict(set)
    for rid, lang in wanted_pairs:
        wanted_by_rid[rid].add(lang)
    wanted_arr = pa.array(list(wanted_by_rid.keys()), type=pa.int64())

    local_fs, _ = filesystem_for("s3://" + shard_path)
    out: dict[tuple[int, str], ParsedRepo] = {}
    with local_fs.open(shard_path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        for batch in pf.iter_batches(
            batch_size=512,
            columns=["repo_id", "repo_path", "commit_id", "files"],
        ):
            mask = pc.is_in(batch.column("repo_id"), value_set=wanted_arr)
            if not pc.any(mask).as_py():
                continue
            filtered = batch.filter(mask)
            for row in filtered.to_pylist():
                rid = int(row.get("repo_id") or 0)
                for lang in wanted_by_rid.get(rid, ()):
                    parsed = build_parsed_repo(row, lang, license_policy=policy)
                    if parsed is not None:
                        out[(rid, lang)] = parsed
    return out


def _prefetch_shards(
    raw_url: str,
    shard_to_wanted: dict[int, list[tuple[int, str]]],
    license_policy: LicensePolicy,
    max_workers: int = 12,
) -> dict[tuple[int, str], ParsedRepo]:
    fs, base_path = filesystem_for(raw_url)
    data_dir = f"{base_path.rstrip('/')}/data"
    shard_paths = sorted(
        [e["name"] for e in fs.ls(data_dir, detail=True) if e["name"].endswith(".parquet")]
    )

    t0 = time.time()
    repos: dict[tuple[int, str], ParsedRepo] = {}
    items = [(sh, shard_paths[sh], pairs) for sh, pairs in shard_to_wanted.items() if sh < len(shard_paths)]
    print(f"Prefetching {len(items)} shards in parallel (ProcessPool spawn workers={max_workers})...", flush=True)
    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=multiprocessing.get_context("spawn"),
    ) as pool:
        futs = {
            pool.submit(_read_one_shard_worker, sp, pairs, license_policy.value): sh
            for sh, sp, pairs in items
        }
        done = 0
        for fut in as_completed(futs):
            repos.update(fut.result())
            done += 1
            if done % 25 == 0 or done == len(items):
                print(
                    f"  prefetched {done}/{len(items)} shards, cached_repos={len(repos)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    return repos


def _summary_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
    s = sorted(values)
    n = len(s)
    return {
        "mean": round(sum(s) / n, 3),
        "p50": round(s[int(0.50 * (n - 1))], 3),
        "p90": round(s[int(0.90 * (n - 1))], 3),
        "max": round(s[-1], 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--census-prefix", required=True)
    parser.add_argument("--raw-url", default="s3://marin-us-east-02a/marin/raw/stack-v3_a7711e3a")
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--target-total", type=int, default=1000)
    parser.add_argument(
        "--license-policy",
        choices=[p.value for p in LicensePolicy],
        default=LicensePolicy.STACK_V3_PRETRAINING.value,
    )
    parser.add_argument("--prefetch-workers", type=int, default=12)
    args = parser.parse_args()
    policy = LicensePolicy(args.license_policy)
    require_permissive = policy is LicensePolicy.PERMISSIVE_ONLY

    t0 = time.time()
    c_prefix = args.census_prefix.rstrip("/")
    c_fs, c_base = filesystem_for(c_prefix)

    # 1. Load providers for Python and Go under selected license policy.
    #    First count how many distinct packages each repo claims (to penalize vendored site-packages bundles).
    prov_files = sorted([e for e in c_fs.ls(f"{c_base}/providers", detail=False) if e.endswith(".parquet")])
    repo_pkg_count: collections.Counter[tuple[str, int]] = collections.Counter()
    prov_records: list[tuple[str, str, int, str, int, int, bool, bool, bool, int]] = []
    repo_to_shard: dict[int, int] = {}

    for pf_path in prov_files:
        with c_fs.open(pf_path, "rb") as fh:
            tbl = pq.read_table(fh)
        cols = tbl.to_pydict()
        for i in range(tbl.num_rows):
            lang = cols["lang"][i]
            if lang not in ("Python", "Go"):
                continue
            is_perm = bool(cols["is_permissive"][i])
            if require_permissive and not is_perm:
                continue
            rid = int(cols["repo_id"][i])
            sh = int(cols["shard_idx"][i])
            pkg = cols["pkg_name"][i]
            repo_to_shard[rid] = sh
            repo_pkg_count[(lang, rid)] += 1
            prov_records.append(
                (
                    lang,
                    pkg,
                    rid,
                    str(cols["repo_path"][i] or ""),
                    sh,
                    int(cols["stars"][i]),
                    bool(cols["is_fork"][i]),
                    is_perm,
                    bool(cols["has_manifest"][i]),
                    int(cols["total_tokens"][i]),
                )
            )

    best_prov: dict[str, dict[str, tuple[tuple[int, ...], int]]] = {"Python": {}, "Go": {}}
    for lang, pkg, rid, rpath, sh, stars, is_fork, is_perm, has_manifest, tot_tok in prov_records:
        # Canonical-repo ranking: strongly prefer repos that aren't vendored bundles (<=5 pkgs),
        # whose repo name matches the package name, non-fork, high stars.
        n_claimed = repo_pkg_count[(lang, rid)]
        not_bundle = 1 if n_claimed <= 5 else 0
        repo_tail = rpath.lower().rsplit("/", 1)[-1].replace("-", "_")
        pkg_norm = pkg.lower().rsplit("/", 1)[-1].replace("-", "_")
        name_match = 1 if (pkg_norm and (pkg_norm == repo_tail or pkg_norm in rpath.lower())) else 0
        rank = (
            not_bundle,
            name_match,
            0 if is_fork else 1,
            stars,
            1 if has_manifest else 0,
            1 if is_perm else 0,
            min(5_000_000, tot_tok),
        )
        cur = best_prov[lang].get(pkg)
        if cur is None or rank > cur[0]:
            best_prov[lang][pkg] = (rank, rid)
    del prov_records

    pkg_map: dict[str, dict[str, int]] = {
        lang: {pkg: val[1] for pkg, val in d.items()} for lang, d in best_prov.items()
    }
    print(f"Loaded {policy.value} package maps: Python={len(pkg_map['Python'])}, Go={len(pkg_map['Go'])}", flush=True)

    # 2. Load repo_edges, rank top seed repos, and count popular dependency repos
    seeds: dict[str, list[tuple[tuple[int, ...], int, int, list[int]]]] = {"Python": [], "Go": []}
    dep_popularity: dict[str, collections.Counter[int]] = {
        "Python": collections.Counter(),
        "Go": collections.Counter(),
    }
    edge_files = sorted([e for e in c_fs.ls(f"{c_base}/repo_edges", detail=False) if e.endswith(".parquet")])
    for ef_path in edge_files:
        with c_fs.open(ef_path, "rb") as fh:
            tbl = pq.read_table(fh)
        cols = tbl.to_pydict()
        for i in range(tbl.num_rows):
            lang = cols["lang"][i]
            if lang not in ("Python", "Go"):
                continue
            is_perm = bool(cols["is_permissive"][i])
            if require_permissive and not is_perm:
                continue
            rid = int(cols["repo_id"][i])
            shard_idx = int(cols["shard_idx"][i])
            repo_to_shard[rid] = shard_idx
            ext_pkgs = cols["external_pkgs"][i] or []
            p_map = pkg_map[lang]
            resolved_targets: list[int] = []
            for pkg in ext_pkgs:
                t_rid = _resolve_go_module(pkg, p_map) if lang == "Go" else p_map.get(pkg)
                if t_rid is not None and t_rid != rid:
                    resolved_targets.append(t_rid)
            resolved_targets = list(dict.fromkeys(resolved_targets))
            if not resolved_targets:
                continue
            for t in resolved_targets:
                dep_popularity[lang][t] += 1
            tot_tok = int(cols["total_tokens"][i])
            # Prefer non-fork, medium-to-large repos with rich cross-repo deps and stars
            score = (
                0 if cols["is_fork"][i] else 1,
                min(12, len(resolved_targets)),
                min(5000, int(cols["stars"][i])),
                min(500_000, tot_tok),
            )
            seeds[lang].append((score, rid, shard_idx, resolved_targets))

    for lang in ("Python", "Go"):
        seeds[lang].sort(key=lambda x: x[0], reverse=True)
        print(f"Found {len(seeds[lang])} {policy.value} {lang} seed repos with >=1 cross-repo dep", flush=True)

    # 3. Select a compact, high-yield working set of shards (~180 shards total) to prefetch in parallel:
    #    - Top 100 most-imported upstream libraries per language
    #    - Seeds colocated in already-selected shards FIRST, plus top high-score seeds up to shard cap
    shard_to_wanted: dict[int, list[tuple[int, str]]] = collections.defaultdict(list)
    selected_seeds: dict[str, list[int]] = {"Python": [], "Go": []}

    for lang in ("Python", "Go"):
        hot_limit = 120 if lang == "Python" else 200
        hot_deps = {rid for rid, _ in dep_popularity[lang].most_common(hot_limit)}
        for rid in hot_deps:
            sh = repo_to_shard.get(rid)
            if sh is not None:
                shard_to_wanted[sh].append((rid, lang))

    # First pass: grab high-score seeds whose shard is ALREADY in shard_to_wanted (zero extra shard reads!)
    # Second pass: add extra shards for seeds (more for Go since Go repos are sparser per shard)
    for lang in ("Python", "Go"):
        hot_limit = 120 if lang == "Python" else 200
        hot_deps = {rid for rid, _ in dep_popularity[lang].most_common(hot_limit)}
        max_extra = 40 if lang == "Python" else 140
        chosen_set: set[int] = set()
        for _, rid, sh, targets in seeds[lang]:
            if len(selected_seeds[lang]) >= 1200:
                break
            if sh in shard_to_wanted and any(t in hot_deps for t in targets):
                selected_seeds[lang].append(rid)
                chosen_set.add(rid)
                shard_to_wanted[sh].append((rid, lang))

        extra_shards = 0
        for _, rid, sh, targets in seeds[lang]:
            if len(selected_seeds[lang]) >= 1200 or extra_shards >= max_extra:
                break
            if rid in chosen_set or not any(t in hot_deps for t in targets):
                continue
            if sh not in shard_to_wanted:
                extra_shards += 1
            selected_seeds[lang].append(rid)
            chosen_set.add(rid)
            shard_to_wanted[sh].append((rid, lang))

        print(
            f"[{lang}] selected {len(selected_seeds[lang])} seeds + {len(hot_deps)} hot deps "
            f"(cumulative shards={len(shard_to_wanted)})",
            flush=True,
        )

    repos_cache = _prefetch_shards(
        args.raw_url,
        shard_to_wanted,
        license_policy=policy,
        max_workers=args.prefetch_workers,
    )
    provider = PreloadedRepoProvider(repos_cache)

    # 4. Build ~1,000 contexts in-memory across 64k / 128k / 256k / 1M buckets
    per_lang_target = args.target_total // 2
    bucket_quotas = {
        "64k-128k": int(per_lang_target * 0.35),
        "128k-256k": int(per_lang_target * 0.30),
        "256k-1M": int(per_lang_target * 0.25),
        "1M+": per_lang_target - int(per_lang_target * 0.35) - int(per_lang_target * 0.30) - int(per_lang_target * 0.25),
    }

    emitted: list[dict[str, Any]] = []
    seen_content_sets: list[frozenset[str]] = []
    dedup_rejected = 0
    license_counts: collections.Counter[str] = collections.Counter()

    for lang in ("Python", "Go"):
        counts_by_bucket: dict[str, int] = {b: 0 for b, _, _ in TARGET_BUCKETS}
        for rid in selected_seeds[lang]:
            if sum(counts_by_bucket.values()) >= per_lang_target:
                break
            repo = provider.get_repo(rid, lang)
            if repo is None:
                continue

            cand_files = sorted(
                repo.files_by_path.keys(),
                key=lambda fp: repo.files_by_path[fp].est_tokens,
                reverse=True,
            )[:4]

            plain_root_text = "\n\n".join(pf.content for pf in repo.files_by_path.values())
            plain_root_shingles = _line_shingles(plain_root_text)

            for f_idx, root_fp in enumerate(cand_files):
                unfilled = [
                    (b, lo, hi)
                    for b, lo, hi in TARGET_BUCKETS
                    if counts_by_bucket[b] < bucket_quotas[b]
                ]
                if not unfilled:
                    break
                target_b, target_lo, target_hi = unfilled[(len(emitted) + f_idx) % len(unfilled)]
                ctx: BuiltContext | None = build_dependency_context(
                    root_repo_id=rid,
                    root_file_path=root_fp,
                    language=lang,
                    pkg_to_repo=pkg_map[lang],
                    provider=provider,
                    max_tokens=target_hi - 1024,
                    max_depth=12,
                    max_files=600,
                )
                if ctx is None or ctx.num_repos < 2 or ctx.total_tokens < 65_536:
                    continue

                b = ctx.length_bucket
                if b not in counts_by_bucket or counts_by_bucket[b] >= bucket_quotas[b]:
                    smaller = [
                        (sb, slo, shi)
                        for sb, slo, shi in TARGET_BUCKETS
                        if counts_by_bucket[sb] < bucket_quotas[sb] and shi <= ctx.total_tokens
                    ]
                    if not smaller:
                        continue
                    sb, _, shi = smaller[-1]
                    ctx = build_dependency_context(
                        root_repo_id=rid,
                        root_file_path=root_fp,
                        language=lang,
                        pkg_to_repo=pkg_map[lang],
                        provider=provider,
                        max_tokens=shi - 1024,
                        max_depth=12,
                        max_files=600,
                    )
                    if ctx is None or ctx.num_repos < 2 or ctx.length_bucket not in counts_by_bucket:
                        continue
                    b = ctx.length_bucket
                    if counts_by_bucket[b] >= bucket_quotas[b]:
                        continue

                cset = frozenset(ctx.content_ids)
                is_dup = False
                for prev in seen_content_sets[-500:]:
                    inter = len(cset & prev)
                    if inter > 0 and (inter / len(cset | prev)) > 0.50:
                        is_dup = True
                        break
                if is_dup:
                    dedup_rejected += 1
                    continue

                seen_content_sets.append(cset)
                counts_by_bucket[b] += 1

                ctx_shingles = _line_shingles(ctx.text)
                containment = (
                    len(ctx_shingles & plain_root_shingles) / max(1, len(ctx_shingles))
                    if ctx_shingles
                    else 0.0
                )

                for fm in ctx.included_files:
                    license_counts[fm["license"]] += 1

                emitted.append(
                    {
                        "context_id": ctx.context_id,
                        "language": ctx.language,
                        "root_repo_id": ctx.root_repo_id,
                        "root_repo_path": ctx.root_repo_path,
                        "root_commit_id": ctx.root_commit_id,
                        "root_file_path": ctx.root_file_path,
                        "text": ctx.text,
                        "total_tokens": ctx.total_tokens,
                        "length_bucket": ctx.length_bucket,
                        "dependency_depth": ctx.dependency_depth,
                        "num_repos": ctx.num_repos,
                        "num_files": ctx.num_files,
                        "cross_repo_tokens": ctx.cross_repo_tokens,
                        "cross_repo_token_fraction": ctx.cross_repo_token_fraction,
                        "root_doc_shingle_containment": round(containment, 4),
                        "included_repos_json": json.dumps(ctx.included_repos),
                        "included_files_json": json.dumps(ctx.included_files),
                        "serialization_format": ctx.serialization_format,
                    }
                )
                if len(emitted) % 25 == 0:
                    print(
                        f"[{lang}] emitted={len(emitted)}, buckets={counts_by_bucket}, "
                        f"dedup_rej={dedup_rejected}, elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
        print(f"Finished {lang}: buckets={counts_by_bucket}, total_emitted={len(emitted)}", flush=True)

    # 5. Write contexts parquet, quality report, and preview
    out_prefix = args.output_prefix.rstrip("/")
    out_fs, out_base = filesystem_for(out_prefix)

    tbl = pa.Table.from_pylist(emitted, schema=OUTPUT_SCHEMA)
    with out_fs.open(f"{out_base}/contexts.parquet", "wb") as fh:
        pq.write_table(tbl, fh, compression="zstd")

    by_bucket: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_lang: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in emitted:
        by_bucket[row["length_bucket"]].append(row)
        by_lang[row["language"]].append(row)

    def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "count": len(rows),
            "total_tokens": sum(r["total_tokens"] for r in rows),
            "tokens": _summary_stats([float(r["total_tokens"]) for r in rows]),
            "dependency_depth": _summary_stats([float(r["dependency_depth"]) for r in rows]),
            "num_repos": _summary_stats([float(r["num_repos"]) for r in rows]),
            "num_files": _summary_stats([float(r["num_files"]) for r in rows]),
            "cross_repo_token_fraction": _summary_stats([float(r["cross_repo_token_fraction"]) for r in rows]),
            "root_doc_shingle_containment": _summary_stats([float(r["root_doc_shingle_containment"]) for r in rows]),
        }

    report = {
        "output_prefix": out_prefix,
        "census_prefix": c_prefix,
        "license_policy": policy.value,
        "elapsed_sec": round(time.time() - t0, 2),
        "shards_prefetched": len(shard_to_wanted),
        "repos_cached": len(repos_cache),
        "total_contexts": len(emitted),
        "dedup_rejected_candidates": dedup_rejected,
        "overall": _summarize_group(emitted),
        "by_language": {k: _summarize_group(v) for k, v in sorted(by_lang.items())},
        "by_bucket": {k: _summarize_group(v) for k, v in sorted(by_bucket.items())},
        "included_file_licenses": license_counts.most_common(),
    }

    with out_fs.open(f"{out_base}/quality_report.json", "wb") as fh:
        fh.write(json.dumps(report, indent=2).encode("utf-8"))

    preview_lines: list[str] = []
    for lang in ("Python", "Go"):
        lang_rows = [r for r in emitted if r["language"] == lang][:3]
        for idx, r in enumerate(lang_rows):
            preview_lines.append(
                f"=== {lang} SAMPLE {idx + 1}: {r['context_id']} "
                f"(bucket={r['length_bucket']}, tokens={r['total_tokens']:,}, "
                f"depth={r['dependency_depth']}, repos={r['num_repos']}, files={r['num_files']}, "
                f"xrepo_frac={r['cross_repo_token_fraction']:.2%}) ==="
            )
            inc_files = json.loads(r["included_files_json"])
            for fm in inc_files[:12]:
                preview_lines.append(
                    f"  [depth={fm['depth']} {'XREPO' if fm['is_cross_repo'] else 'ROOT '}] "
                    f"{fm['repo_path']}@{fm['commit_id'][:8]} :: {fm['file_path']} "
                    f"({fm['license']}, ~{fm['est_tokens']} tok)"
                )
            if len(inc_files) > 12:
                preview_lines.append(f"  ... ({len(inc_files) - 12} more files)")
            preview_lines.append("--- text head (first 15 lines) ---")
            preview_lines.extend(r["text"].splitlines()[:15])
            preview_lines.append("")
    preview_text = "\n".join(preview_lines)
    with out_fs.open(f"{out_base}/sample_preview.txt", "wb") as fh:
        fh.write(preview_text.encode("utf-8"))

    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        (Path(out_dir) / "quality_report.json").write_text(json.dumps(report, indent=2))
        (Path(out_dir) / "sample_preview.txt").write_text(preview_text)

    print("=== SAMPLE CONTEXTS QUALITY REPORT ===")
    print(json.dumps(report, indent=2))
    print("\n=== SAMPLE PREVIEW ===")
    print(preview_text[:3500])


if __name__ == "__main__":
    main()
