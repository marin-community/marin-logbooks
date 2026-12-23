#!/usr/bin/env python3
"""Stage 4 of production build: aggregate per-replica stats into a global production quality & yield report."""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
from typing import Any

from rigging.filesystem.buckets import filesystem_for


def _load_report(path: str) -> dict[str, Any]:
    fs, base = filesystem_for(path)
    with fs.open(base, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def _build_combined_report(base_rep: dict[str, Any], topup_rep: dict[str, Any]) -> dict[str, Any]:
    total_contexts = int(base_rep["total_contexts"]) + int(topup_rep["total_contexts"])
    total_tokens = int(base_rep["total_tokens"]) + int(topup_rep["total_tokens"])
    by_bucket: dict[str, Any] = {}
    for b in ("32k-64k", "64k-128k", "128k-256k"):
        b_base = base_rep.get("by_bucket", {}).get(b, {})
        b_top = topup_rep.get("by_bucket", {}).get(b, {})
        bc = int(b_base.get("contexts", 0)) + int(b_top.get("contexts", 0))
        bt = int(b_base.get("tokens", 0)) + int(b_top.get("tokens", 0))
        bp = int(b_base.get("parquet_files", 0)) + int(b_top.get("parquet_files", 0))
        if bc == 0 and bt == 0:
            continue
        by_bucket[b] = {
            "contexts": bc,
            "tokens": bt,
            "tokens_B": round(bt / 1e9, 3),
            "share": round(bt / max(1, total_tokens), 4),
            "parquet_files": bp,
        }
    by_language: dict[str, Any] = {}
    for l in ("Python", "JS/TS", "Go", "Rust"):
        lc = int(base_rep["by_language"][l]["contexts"]) + int(topup_rep["by_language"][l]["contexts"])
        lt = int(base_rep["by_language"][l]["tokens"]) + int(topup_rep["by_language"][l]["tokens"])
        by_language[l] = {
            "contexts": lc,
            "tokens": lt,
            "tokens_B": round(lt / 1e9, 3),
            "share": round(lt / max(1, total_tokens), 4),
        }
    by_lb: dict[str, float] = {}
    for k in sorted(
        set(base_rep["by_language_and_bucket_tokens_B"].keys())
        | set(topup_rep["by_language_and_bucket_tokens_B"].keys())
    ):
        v = float(base_rep["by_language_and_bucket_tokens_B"].get(k, 0.0)) + float(
            topup_rep["by_language_and_bucket_tokens_B"].get(k, 0.0)
        )
        by_lb[k] = round(v, 3)

    return {
        "base_prefix": base_rep["prod_prefix"],
        "topup_prefix": topup_rep["prod_prefix"],
        "total_contexts": total_contexts,
        "total_tokens": total_tokens,
        "total_tokens_B": round(total_tokens / 1e9, 3),
        "by_bucket": by_bucket,
        "by_language": by_language,
        "by_language_and_bucket_tokens_B": by_lb,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prod-prefix", required=True)
    parser.add_argument("--combine-with-report", default="")
    args = parser.parse_args()

    prefix = args.prod_prefix.rstrip("/")
    fs, base = filesystem_for(prefix)
    stat_files = sorted([e for e in fs.ls(f"{base}/stats", detail=False) if e.endswith(".json")])

    total_contexts = 0
    total_tokens = 0
    dedup_rejected = 0
    dedup_rejected_vs_prior = 0
    prior_contexts_loaded = 0
    shards_scanned = 0
    repos_scanned = 0
    sum_depth = 0
    sum_repos = 0
    sum_files = 0
    sum_xrepo_frac = 0.0
    max_single_file_uses_per_task = 0
    by_lb_counts: collections.Counter[str] = collections.Counter()
    by_lb_tokens: collections.Counter[str] = collections.Counter()
    by_lang_counts: collections.Counter[str] = collections.Counter()
    by_lang_tokens: collections.Counter[str] = collections.Counter()
    by_bucket_counts: collections.Counter[str] = collections.Counter()
    by_bucket_tokens: collections.Counter[str] = collections.Counter()
    license_counts: collections.Counter[str] = collections.Counter()
    chunks_written: collections.Counter[str] = collections.Counter()

    for sf in stat_files:
        with fs.open(sf, "rb") as fh:
            d = json.loads(fh.read().decode("utf-8"))
        total_contexts += int(d["total_contexts"])
        total_tokens += int(d["total_tokens"])
        dedup_rejected += int(d["dedup_rejected"])
        dedup_rejected_vs_prior += int(d.get("dedup_rejected_vs_prior", 0))
        prior_contexts_loaded += int(d.get("prior_contexts_loaded", 0))
        shards_scanned += int(d["shards_scanned"])
        repos_scanned += int(d["repos_scanned"])
        sum_depth += int(d["sum_depth"])
        sum_repos += int(d["sum_repos"])
        sum_files += int(d["sum_files"])
        sum_xrepo_frac += float(d["sum_xrepo_frac"])
        max_single_file_uses_per_task = max(max_single_file_uses_per_task, int(d["max_single_cross_file_uses"]))

        for k, v in d["by_lang_bucket_counts"].items():
            by_lb_counts[k] += int(v)
            lang, b = k.split(":", 1)
            by_lang_counts[lang] += int(v)
            by_bucket_counts[b] += int(v)
        for k, v in d["by_lang_bucket_tokens"].items():
            by_lb_tokens[k] += int(v)
            lang, b = k.split(":", 1)
            by_lang_tokens[lang] += int(v)
            by_bucket_tokens[b] += int(v)
        for lic, v in d["license_counts"].items():
            license_counts[lic] += int(v)
        for b, v in d["chunks_written"].items():
            chunks_written[b] += int(v)

    denom = max(1, total_contexts)
    report: dict[str, Any] = {
        "prod_prefix": prefix,
        "num_replicas_reported": len(stat_files),
        "shards_scanned": shards_scanned,
        "repos_scanned": repos_scanned,
        "total_contexts": total_contexts,
        "total_tokens": total_tokens,
        "total_tokens_B": round(total_tokens / 1e9, 3),
        "dedup_rejected": dedup_rejected,
        "dedup_rejected_vs_prior": dedup_rejected_vs_prior,
        "prior_contexts_loaded": prior_contexts_loaded,
        "mean_tokens_per_context": round(total_tokens / denom, 1),
        "mean_dependency_depth": round(sum_depth / denom, 3),
        "mean_repos_per_context": round(sum_repos / denom, 3),
        "mean_files_per_context": round(sum_files / denom, 3),
        "mean_cross_repo_token_fraction": round(sum_xrepo_frac / denom, 4),
        "max_single_cross_file_uses_per_replica": max_single_file_uses_per_task,
        "by_bucket": {
            b: {
                "contexts": by_bucket_counts[b],
                "tokens": by_bucket_tokens[b],
                "tokens_B": round(by_bucket_tokens[b] / 1e9, 3),
                "parquet_files": chunks_written[b],
            }
            for b in ("32k-64k", "64k-128k", "128k-256k")
            if by_bucket_counts[b] > 0 or chunks_written[b] > 0
        },
        "by_language": {
            l: {
                "contexts": by_lang_counts[l],
                "tokens": by_lang_tokens[l],
                "tokens_B": round(by_lang_tokens[l] / 1e9, 3),
            }
            for l in ("Python", "JS/TS", "Go", "Rust")
        },
        "by_language_and_bucket_tokens_B": {
            k: round(v / 1e9, 3) for k, v in sorted(by_lb_tokens.items())
        },
        "included_file_licenses_top20": license_counts.most_common(20),
    }

    with fs.open(f"{base}/report.json", "wb") as fh:
        fh.write(json.dumps(report, indent=2).encode("utf-8"))

    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        (Path(out_dir) / "prod_report.json").write_text(json.dumps(report, indent=2))

    print("=== PRODUCTION BUILD REPORT ===")
    print(json.dumps(report, indent=2))

    if args.combine_with_report:
        base_rep = _load_report(args.combine_with_report)
        combined = _build_combined_report(base_rep, report)
        with fs.open(f"{base}/combined_report.json", "wb") as fh:
            fh.write(json.dumps(combined, indent=2).encode("utf-8"))
        print("=== COMBINED PRODUCTION REPORT (BASE + TOPUP) ===")
        print(json.dumps(combined, indent=2))


if __name__ == "__main__":
    main()
