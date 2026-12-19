#!/usr/bin/env python3
"""In-region probe of Stack v3 raw/processed layout, schema, licenses, and manifests."""

from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

BUCKETS_TO_CHECK = [
    "s3://marin-us-east-02a/marin",
    "s3://marin-rno2a/marin",
]

PREFIXES_TO_CHECK = [
    "raw",
    "processed",
    "normalized",
]

MANIFEST_NAMES = {
    "go.mod",
    "Cargo.toml",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "package.json",
    "requirements.txt",
}


def find_stack_v3_paths() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for bucket in BUCKETS_TO_CHECK:
        for prefix in PREFIXES_TO_CHECK:
            url = f"{bucket}/{prefix}"
            try:
                fs, path = filesystem_for(url)
                entries = fs.ls(path, detail=False)
                matches = [f"s3://{e}" for e in entries if "stack-v3" in e or "stack_v3" in e]
                if matches:
                    found[url] = sorted(matches)
            except Exception as exc:
                found[url] = [f"ERROR: {type(exc).__name__}: {exc}"]
    return found


def deduplicate_files(files: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    for f in files:
        key = (f.get("file_path") or "", f.get("content_id") or "")
        seen.setdefault(key, f)
    return list(seen.values())


def probe_raw_dataset(raw_url: str, max_shards: int) -> dict[str, Any]:
    fs, base_path = filesystem_for(raw_url)
    data_dir = f"{base_path.rstrip('/')}/data"
    if not fs.exists(data_dir):
        data_dir = base_path.rstrip("/")
    all_entries = fs.ls(data_dir, detail=True)
    parquet_entries = sorted(
        [e for e in all_entries if e["name"].endswith(".parquet")],
        key=lambda e: e["name"],
    )
    total_shards = len(parquet_entries)
    total_bytes = sum(int(e.get("size", 0)) for e in parquet_entries)

    schema_str = ""
    sample_repos: list[dict[str, Any]] = []
    lang_repo_counts: collections.Counter[str] = collections.Counter()
    lang_file_counts: collections.Counter[str] = collections.Counter()
    lang_bytes: collections.Counter[str] = collections.Counter()
    license_type_counts: collections.Counter[str] = collections.Counter()
    detected_license_counts: collections.Counter[str] = collections.Counter()
    manifest_counts: collections.Counter[str] = collections.Counter()
    manifest_samples: dict[str, list[str]] = collections.defaultdict(list)
    vendor_counts: collections.Counter[str] = collections.Counter()

    repos_scanned = 0
    raw_files_total = 0
    dedup_files_total = 0
    shards_scanned = 0

    for entry in parquet_entries[:max_shards]:
        shards_scanned += 1
        with fs.open(entry["name"], "rb") as fh:
            pf = pq.ParquetFile(fh)
            if not schema_str:
                schema_str = str(pf.schema_arrow)
            for batch in pf.iter_batches(batch_size=256):
                rows = batch.to_pylist()
                for row in rows:
                    repos_scanned += 1
                    files_raw = row.get("files") or []
                    raw_files_total += len(files_raw)
                    files = deduplicate_files(files_raw)
                    dedup_files_total += len(files)

                    if len(sample_repos) < 10:
                        sample_repos.append(
                            {
                                "repo_path": row.get("repo_path"),
                                "repo_id": row.get("repo_id"),
                                "commit_id": row.get("commit_id"),
                                "num_files_raw": len(files_raw),
                                "num_files_dedup": len(files),
                                "sample_files": [
                                    {
                                        "file_path": f.get("file_path"),
                                        "language": f.get("language"),
                                        "license_type": f.get("license_type"),
                                        "detected_licenses": f.get("detected_licenses"),
                                        "is_vendor": f.get("is_vendor"),
                                        "size_bytes": f.get("size_bytes"),
                                    }
                                    for f in files[:3]
                                ],
                            }
                        )

                    repo_langs: set[str] = set()
                    repo_manifests: set[str] = set()
                    for f in files:
                        lang = str(f.get("language") or "UNKNOWN")
                        repo_langs.add(lang)
                        lang_file_counts[lang] += 1
                        lang_bytes[lang] += int(f.get("size_bytes") or 0)
                        license_type_counts[str(f.get("license_type") or "NONE")] += 1
                        for lic in f.get("detected_licenses") or ["NONE"]:
                            detected_license_counts[str(lic)] += 1
                        vendor_counts[str(bool(f.get("is_vendor")))] += 1

                        fp = f.get("file_path") or ""
                        name = PurePosixPath(fp).name
                        if name in MANIFEST_NAMES:
                            repo_manifests.add(name)
                            if len(manifest_samples[name]) < 3:
                                content = (f.get("content") or "")[:400]
                                manifest_samples[name].append(f"[{row.get('repo_path')}:{fp}]\n{content}")

                    for lang in repo_langs:
                        lang_repo_counts[lang] += 1
                    for m in repo_manifests:
                        manifest_counts[m] += 1

    return {
        "raw_url": raw_url,
        "total_shards": total_shards,
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024**3), 2),
        "shards_scanned": shards_scanned,
        "repos_scanned": repos_scanned,
        "raw_files_total": raw_files_total,
        "dedup_files_total": dedup_files_total,
        "dedup_ratio": round(raw_files_total / max(1, dedup_files_total), 2),
        "schema": schema_str,
        "sample_repos": sample_repos,
        "top_languages_by_repos": lang_repo_counts.most_common(25),
        "top_languages_by_files": lang_file_counts.most_common(25),
        "top_languages_by_bytes": lang_bytes.most_common(25),
        "license_type_counts": license_type_counts.most_common(20),
        "top_detected_licenses": detected_license_counts.most_common(30),
        "vendor_counts": dict(vendor_counts),
        "manifest_repo_counts": dict(manifest_counts),
        "manifest_samples": dict(manifest_samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-shards", type=int, default=3)
    parser.add_argument(
        "--output-url",
        default="s3://marin-us-east-02a/marin/experiments/crossrepo-longctx/probe_report.json",
    )
    args = parser.parse_args()

    found = find_stack_v3_paths()
    print("=== DISCOVERED STACK-V3 PATHS ===")
    print(json.dumps(found, indent=2))

    raw_candidates: list[str] = []
    for key, vals in found.items():
        if key.endswith("/raw"):
            for v in vals:
                if not v.startswith("ERROR:"):
                    raw_candidates.append(v)

    report: dict[str, Any] = {"discovered_paths": found, "raw_probes": []}
    for cand in raw_candidates[:1]:
        print(f"\n=== PROBING {cand} (max_shards={args.max_shards}) ===")
        probe = probe_raw_dataset(cand, max_shards=args.max_shards)
        report["raw_probes"].append(probe)
        summary = {k: v for k, v in probe.items() if k not in ("sample_repos", "manifest_samples")}
        print(json.dumps(summary, indent=2))
        print("\n=== SAMPLE REPOS (first 3) ===")
        print(json.dumps(probe["sample_repos"][:3], indent=2))

    out_dir = os.environ.get("IRIS_OUTPUT_DIR")
    if out_dir:
        out_path = Path(out_dir) / "probe_report.json"
        out_path.write_text(json.dumps(report, indent=2))
        print(f"Wrote {out_path}")

    try:
        fs, s3_path = filesystem_for(args.output_url)
        with fs.open(s3_path, "wb") as fh:
            fh.write(json.dumps(report, indent=2).encode("utf-8"))
        print(f"Wrote {args.output_url}")
    except Exception as exc:
        print(f"WARNING: failed to write {args.output_url}: {exc}")


if __name__ == "__main__":
    main()
