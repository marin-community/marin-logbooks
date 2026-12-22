#!/usr/bin/env python3
"""Merge all per-source parquets in regional S3, write manifest.json/csv, and validate invariants."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

from build_seed_tasks import MASTER_SEED

def main() -> None:
    sources_path = Path(sys.argv[1])
    s3_prefix = sys.argv[2]
    sources = json.loads(sources_path.read_text(encoding="utf-8"))

    fs, root_path = fsspec.core.url_to_fs(s3_prefix)
    per_dir = f"{root_path.rstrip('/')}/per_source"

    tables: list[pa.Table] = []
    manifest: list[dict] = []

    for src in sources:
        slug = src["slug"]
        meta_path = f"{per_dir}/{slug}.meta.json"
        pq_path = f"{per_dir}/{slug}.parquet"
        if slug == "webuniverse_nsl_webuniverse_env":
            manifest.append({
                "slug": slug,
                "source": src["label"],
                "repo": src["repo"],
                "revision": src["revision"],
                "kept_rows": 0,
                "total_rows": 0,
                "seed": MASTER_SEED,
                "license": src["license"],
                "agentic": src["agentic"],
                "fuzzed": False,
                "status": "skipped",
                "notes": "Skipped gated WebUniverse-Env per user authorization (2026-12-17 update).",
            })
            continue
        if not fs.exists(meta_path) or not fs.exists(pq_path):
            raise RuntimeError(f"Missing built artifact for {slug} in {per_dir}")
        meta = json.loads(fs.cat_file(meta_path).decode("utf-8"))
        if meta.get("status") != "ok" or meta.get("kept_rows", 0) <= 0:
            raise RuntimeError(f"Source {slug} not ok: {meta.get('status')} kept={meta.get('kept_rows')}")
        if src.get("is_eval") and not meta.get("fuzzed"):
            raise RuntimeError(f"SAFETY STOP: Eval source {slug} is NOT marked fuzzed!")
        manifest.append(meta)
        with fs.open(pq_path, "rb") as f:
            tables.append(pq.read_table(f))

    merged = pa.concat_tables(tables)
    n = merged.num_rows

    # Validate invariants
    tasks = merged["TASK"].to_pylist()
    models = merged["MODEL"].to_pylist()
    resps = merged["RESPONSE"].to_pylist()
    harnesses = merged["HARNESS"].to_pylist()
    backends = merged["BACKEND"].to_pylist()
    sources_col = merged["SOURCE"].to_pylist()
    revs = merged["REVISION"].to_pylist()

    empty_tasks = sum(1 for t in tasks if not t or not t.strip())
    nonempty_models = sum(1 for m in models if m != "")
    nonempty_resps = sum(1 for r in resps if r != "")
    bad_agentic = sum(1 for h, b in zip(harnesses, backends) if b == "daytona:data" and h not in ("pi", "opencode"))
    bad_nonagentic = sum(1 for h, b in zip(harnesses, backends) if b == "" and h != "")

    assert empty_tasks == 0, f"Found {empty_tasks} empty TASK rows!"
    assert nonempty_models == 0, f"Found {nonempty_models} non-empty MODEL rows!"
    assert nonempty_resps == 0, f"Found {nonempty_resps} non-empty RESPONSE rows!"
    assert bad_agentic == 0, f"Found {bad_agentic} agentic rows with invalid HARNESS!"
    assert bad_nonagentic == 0, f"Found {bad_nonagentic} non-agentic rows with non-empty HARNESS!"

    h_counts = Counter(harnesses)
    b_counts = Counter(backends)

    with tempfile.TemporaryDirectory(prefix="seed_merge_") as td:
        td_path = Path(td)
        out_pq = td_path / "seed_tasks.parquet"
        out_mj = td_path / "manifest.json"
        out_mc = td_path / "manifest.csv"

        pq.write_table(merged, out_pq, compression="zstd")
        out_mj.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        csv_fields = [
            "source", "repo", "revision", "kept_rows", "total_rows",
            "seed", "license", "agentic", "fuzzed", "status", "notes",
        ]
        with open(out_mc, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
            w.writeheader()
            for m in manifest:
                row = dict(m)
                row.setdefault("fuzzed", False)
                w.writerow(row)

        pq_mb = out_pq.stat().st_size / (1024 * 1024)
        fs.put_file(str(out_pq), f"{root_path.rstrip('/')}/seed_tasks.parquet")
        fs.put_file(str(out_mj), f"{root_path.rstrip('/')}/manifest.json")
        fs.put_file(str(out_mc), f"{root_path.rstrip('/')}/manifest.csv")

    print(f"=== MERGE & VALIDATION PASSED ===")
    print(f"Sources included: {len(tables)} / {len(sources)} (skipped: 1 = WebUniverse-Env)")
    print(f"Total rows: {n:,}")
    print(f"Parquet size (zstd): {pq_mb:.1f} MB")
    print(f"Harness counts: {dict(h_counts)}")
    print(f"Backend counts: {dict(b_counts)}")
    print(f"Distinct SOURCE values: {len(set(sources_col))}")
    print(f"Fuzzed eval rows: {sum(1 for r in revs if 'fuzzed:rdolmedo/synth-data' in r):,}")
    print(f"Output S3: {s3_prefix.rstrip('/')}/seed_tasks.parquet")


if __name__ == "__main__":
    main()
