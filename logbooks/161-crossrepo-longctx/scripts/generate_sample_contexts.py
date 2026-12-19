#!/usr/bin/env python3
"""Generate ~1,000 cross-repo Python & Go dependency-linked contexts (64k-1M) and a quality/dedup report."""

from __future__ import annotations

import argparse
import collections
import hashlib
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


class ShardIndexedRepoProvider:
    """Lazy shard-backed permissive repo provider with in-memory cache."""

    def __init__(
        self,
        raw_url: str,
        repo_to_shard: dict[int, int],
        needed_repos_by_shard: dict[int, set[int]],
        license_policy: LicensePolicy,
    ) -> None:
        self._fs, base_path = filesystem_for(raw_url)
        data_dir = f"{base_path.rstrip('/')}/data"
        self._shard_paths = sorted(
            [e["name"] for e in self._fs.ls(data_dir, detail=True) if e["name"].endswith(".parquet")]
        )
        self._repo_to_shard = repo_to_shard
        self._needed_by_shard = needed_repos_by_shard
        self._license_policy = license_policy
        self._loaded_shards: set[tuple[int, str]] = set()
        self._cache: dict[tuple[int, str], ParsedRepo | None] = {}
        self.shards_read = 0

    def get_repo(self, repo_id: int, language: str) -> ParsedRepo | None:
        key = (repo_id, language)
        if key in self._cache:
            return self._cache[key]
        shard_idx = self._repo_to_shard.get(repo_id)
        if shard_idx is None or shard_idx >= len(self._shard_paths):
            self._cache[key] = None
            return None
        if (shard_idx, language) not in self._loaded_shards:
            self._load_shard(shard_idx, language, extra_repo_id=repo_id)
        return self._cache.get(key)

    def _load_shard(self, shard_idx: int, language: str, extra_repo_id: int) -> None:
        wanted = set(self._needed_by_shard.get(shard_idx, ()))
        wanted.add(extra_repo_id)
        shard_path = self._shard_paths[shard_idx]
        self.shards_read += 1
        with self._fs.open(shard_path, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for batch in pf.iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    rid = int(row.get("repo_id") or 0)
                    if rid in wanted:
                        self._cache[(rid, language)] = build_parsed_repo(
                            row, language, license_policy=self._license_policy
                        )
        for rid in wanted:
            self._cache.setdefault((rid, language), None)
        self._loaded_shards.add((shard_idx, language))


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
    args = parser.parse_args()
    policy = LicensePolicy(args.license_policy)
    require_permissive = policy is LicensePolicy.PERMISSIVE_ONLY

    t0 = time.time()
    c_prefix = args.census_prefix.rstrip("/")
    c_fs, c_base = filesystem_for(c_prefix)

    # 1. Load providers for Python and Go under selected license policy
    best_prov: dict[str, dict[str, tuple[tuple[int, ...], int]]] = {"Python": {}, "Go": {}}
    repo_to_shard: dict[int, int] = {}
    prov_files = sorted([e for e in c_fs.ls(f"{c_base}/providers", detail=False) if e.endswith(".parquet")])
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
            repo_to_shard[rid] = int(cols["shard_idx"][i])
            pkg = cols["pkg_name"][i]
            rank = (
                1 if is_perm else 0,
                1 if cols["has_manifest"][i] else 0,
                0 if cols["is_fork"][i] else 1,
                int(cols["stars"][i]),
                int(cols["total_tokens"][i]),
            )
            cur = best_prov[lang].get(pkg)
            if cur is None or rank > cur[0]:
                best_prov[lang][pkg] = (rank, rid)

    pkg_map: dict[str, dict[str, int]] = {
        lang: {pkg: val[1] for pkg, val in d.items()} for lang, d in best_prov.items()
    }
    print(f"Loaded {policy.value} package maps: Python={len(pkg_map['Python'])}, Go={len(pkg_map['Go'])}", flush=True)

    # 2. Load repo_edges and rank seed repos with cross-repo dependencies
    seeds: dict[str, list[tuple[tuple[int, ...], int, int, list[int]]]] = {"Python": [], "Go": []}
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
            score = (
                0 if cols["is_fork"][i] else 1,
                min(10, len(resolved_targets)),
                int(cols["stars"][i]),
                int(cols["total_tokens"][i]),
            )
            seeds[lang].append((score, rid, shard_idx, resolved_targets))

    for lang in ("Python", "Go"):
        seeds[lang].sort(key=lambda x: x[0], reverse=True)
        print(f"Found {len(seeds[lang])} {policy.value} {lang} seed repos with >=1 cross-repo dep", flush=True)

    # Pre-register top seeds and their direct deps so each shard load caches them in one pass
    needed_by_shard: dict[int, set[int]] = collections.defaultdict(set)
    for lang in ("Python", "Go"):
        for _, rid, sh, targets in seeds[lang][:1500]:
            needed_by_shard[sh].add(rid)
            for t in targets:
                t_sh = repo_to_shard.get(t)
                if t_sh is not None:
                    needed_by_shard[t_sh].add(t)

    provider = ShardIndexedRepoProvider(args.raw_url, repo_to_shard, needed_by_shard, policy)

    # Target quotas per (language, bucket)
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
        # Also allow 32k-64k overflow if 1M+ is sparse, while prioritizing 64k-1M
        for _, rid, _, _ in seeds[lang]:
            if sum(counts_by_bucket.values()) >= per_lang_target:
                break
            repo = provider.get_repo(rid, lang)
            if repo is None:
                continue

            # Pick candidate root files in this repo (largest/richest files first, up to 5 per repo)
            cand_files = sorted(
                repo.files_by_path.keys(),
                key=lambda fp: repo.files_by_path[fp].est_tokens,
                reverse=True,
            )[:6]

            # Build plain root-repo shingles once for dedup overlap reporting
            plain_root_text = "\n\n".join(pf.content for pf in repo.files_by_path.values())
            plain_root_shingles = _line_shingles(plain_root_text)

            for root_fp in cand_files:
                # Choose an unfilled bucket cap to target
                unfilled = [
                    (b, lo, hi)
                    for b, lo, hi in TARGET_BUCKETS
                    if counts_by_bucket[b] < bucket_quotas[b]
                ]
                if not unfilled:
                    break
                # Try the largest unfilled bucket cap first so we discover natural reachability
                target_b, target_lo, target_hi = unfilled[-1]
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
                    # Check if trimming to a smaller unfilled bucket works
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

                # Dedup check against already-emitted contexts (Jaccard > 0.5 on content_id set)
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

                # Compute shingle containment in plain root repo doc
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
                if len(emitted) % 50 == 0:
                    print(
                        f"[{lang}] emitted={len(emitted)}, buckets={counts_by_bucket}, "
                        f"shards_read={provider.shards_read}, elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
        print(f"Finished {lang}: buckets={counts_by_bucket}, total_emitted={len(emitted)}")

    # 3. Write contexts parquet & quality report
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
        "shards_read": provider.shards_read,
        "total_contexts": len(emitted),
        "dedup_rejected_candidates": dedup_rejected,
        "overall": _summarize_group(emitted),
        "by_language": {k: _summarize_group(v) for k, v in sorted(by_lang.items())},
        "by_bucket": {k: _summarize_group(v) for k, v in sorted(by_bucket.items())},
        "included_file_licenses": license_counts.most_common(),
    }

    with out_fs.open(f"{out_base}/quality_report.json", "wb") as fh:
        fh.write(json.dumps(report, indent=2).encode("utf-8"))

    # Write human-readable preview of 3 Python + 3 Go contexts for inspection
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
            for fm in inc_files[:15]:
                preview_lines.append(
                    f"  [depth={fm['depth']} {'XREPO' if fm['is_cross_repo'] else 'ROOT '}] "
                    f"{fm['repo_path']}@{fm['commit_id'][:8]} :: {fm['file_path']} "
                    f"({fm['license']}, ~{fm['est_tokens']} tok)"
                )
            if len(inc_files) > 15:
                preview_lines.append(f"  ... ({len(inc_files) - 15} more files)")
            preview_lines.append("--- text head (first 20 lines) ---")
            preview_lines.extend(r["text"].splitlines()[:20])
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
    print(preview_text[:4000])


if __name__ == "__main__":
    main()
