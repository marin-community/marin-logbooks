#!/usr/bin/env python3
"""Merge 20261217-v2/seed_tasks.parquet with all 20261217-v3-shards/*.parquet
(Ricardo Stage 3 -> 50k, ThreeJS -> 5k, EnigmaDecrypt -> 5k, OfficeRL-500 decoded+rules,
CUA-Gym 5k bundles+reward.py, WebUniverse-Env fuzzed via rdolmedo/synth-data@d1498ae96e77),
upgrade ScaleCUA + NeMo Gym ENVIRONMENT columns in-place, write 20261217-v3/seed_tasks.parquet
+ manifest.json + manifest.csv to s3://marin-rno2a, and print the full before/after table."""
from __future__ import annotations

import csv
import io
import json
import logging
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

from livecheck_cuagym import CUA_DOCKERFILE
from livecheck_nemo_4 import FINANCE_DOCKERFILE, LITMUS_DOCKERFILE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("merge_v3")

V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"
SHARDS_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3-shards"
V3_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3"


def main() -> None:
    t0 = time.time()
    fs, v2_root = fsspec.core.url_to_fs(V2_S3)
    v2_root = v2_root.rstrip("/")
    _, shards_root = fsspec.core.url_to_fs(SHARDS_S3)
    shards_root = shards_root.rstrip("/")
    _, v3_root = fsspec.core.url_to_fs(V3_S3)
    v3_root = v3_root.rstrip("/")
    fs.makedirs(v3_root, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="merge_v3_") as td:
        td_p = Path(td)
        v2_pq = td_p / "v2.parquet"
        log.info("Downloading v2 parquet...")
        fs.get_file(f"{v2_root}/seed_tasks.parquet", str(v2_pq))
        v2_tbl = pq.read_table(v2_pq)
        schema = v2_tbl.schema
        log.info("Loaded v2 parquet: %d rows, %d cols", v2_tbl.num_rows, len(schema))

        # Count before per slug
        before_counts = Counter(tid.split(":", 1)[0] for tid in v2_tbl["TASK_ID"].to_pylist())

        # Discover all v3 shards
        shard_files = sorted(f for f in fs.ls(shards_root, detail=False) if f.endswith(".parquet"))
        shard_tables: dict[str, pa.Table] = {}
        shard_metas: dict[str, dict[str, Any]] = {}
        for sf in shard_files:
            slug = Path(sf).stem
            lp = td_p / f"{slug}.parquet"
            fs.get_file(sf, str(lp))
            st = pq.read_table(lp).cast(schema)
            shard_tables[slug] = st
            mp = sf[:-len(".parquet")] + ".meta.json"
            if fs.exists(mp):
                shard_metas[slug] = json.loads(fs.cat_file(mp))
            log.info("Loaded v3 shard %s: %d rows", slug, st.num_rows)

        replace_slugs = set(shard_tables.keys())
        log.info("Replacing %d slugs from v3 shards: %s", len(replace_slugs), sorted(replace_slugs))

        # Keep non-replaced rows from v2, upgrading ENVIRONMENT for ScaleCUA + NeMo Gym in-place
        tids = v2_tbl["TASK_ID"].to_pylist()
        keep_indices = [i for i, tid in enumerate(tids) if tid.split(":", 1)[0] not in replace_slugs]
        kept_tbl = v2_tbl.take(keep_indices)

        # In-place ENVIRONMENT upgrade for ScaleCUA & 3 sandboxed NeMo Gym sources
        env_overrides = {
            "extreme1228_scalecua": (CUA_DOCKERFILE, "/home/user"),
            "nvidia_nemotron_rl_litmus_bench_v0_3": (LITMUS_DOCKERFILE, "/workspace"),
            "nvidia_nemotron_rl_agentic_finance_v1": (FINANCE_DOCKERFILE, "/workspace"),
            "nvidia_nemotron_rl_finance_tool_calling_v1": (FINANCE_DOCKERFILE, "/workspace"),
        }
        kept_tids = kept_tbl["TASK_ID"].to_pylist()
        envs = kept_tbl["ENVIRONMENT"].to_pylist()
        wds = kept_tbl["WORKDIR"].to_pylist()
        upgraded = 0
        for i, tid in enumerate(kept_tids):
            sl = tid.split(":", 1)[0]
            if sl in env_overrides:
                envs[i], wds[i] = env_overrides[sl]
                upgraded += 1
        log.info("Upgraded ENVIRONMENT/WORKDIR in-place for %d rows (ScaleCUA + NeMo Gym)", upgraded)
        env_idx = kept_tbl.schema.get_field_index("ENVIRONMENT")
        wd_idx = kept_tbl.schema.get_field_index("WORKDIR")
        kept_tbl = kept_tbl.set_column(env_idx, "ENVIRONMENT", pa.array(envs, type=pa.string()))
        kept_tbl = kept_tbl.set_column(wd_idx, "WORKDIR", pa.array(wds, type=pa.string()))

        # Concatenate kept + all v3 shards
        parts = [kept_tbl] + [shard_tables[s] for s in sorted(shard_tables)]
        merged = pa.concat_tables(parts)
        after_counts = Counter(tid.split(":", 1)[0] for tid in merged["TASK_ID"].to_pylist())
        log.info("Merged v3 parquet: %d rows (was %d, delta=%+d)", merged.num_rows, v2_tbl.num_rows, merged.num_rows - v2_tbl.num_rows)

        out_pq = td_p / "seed_tasks.parquet"
        pq.write_table(merged, out_pq, compression="zstd", row_group_size=10000)
        size_mb = out_pq.stat().st_size / (1024 * 1024)
        log.info("Wrote %s (%.1f MB zstd); uploading to %s/seed_tasks.parquet ...", out_pq, size_mb, V3_S3)
        fs.put_file(str(out_pq), f"{v3_root}/seed_tasks.parquet")

        # Update manifest.json & manifest.csv with exact before/after counts & v3 metadata
        manifest = json.loads(fs.cat_file(f"{v2_root}/manifest.json"))
        by_slug = {r["slug"]: r for r in manifest}
        for slug, count in sorted(after_counts.items()):
            rec = by_slug.get(slug)
            if rec is None:
                rec = {"slug": slug}
                manifest.append(rec)
                by_slug[slug] = rec
            rec["kept_before_v3"] = before_counts.get(slug, 0)
            rec["kept"] = count
            if slug in shard_metas:
                sm = shard_metas[slug]
                if sm.get("total_upstream"):
                    rec["total"] = sm["total_upstream"]
                if sm.get("revision"):
                    rec["revision"] = sm["revision"]
                if sm.get("license"):
                    rec["license"] = sm["license"]
                if sm.get("source"):
                    rec["source"] = sm["source"]
                if "rewritten" in sm:
                    rec["rewritten"] = sm["rewritten"]
                    rec["real_verifier_kept"] = sm.get("real_verifier_kept", 0)

        with fs.open(f"{v3_root}/manifest.json", "wb") as f:
            f.write(json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"))

        # Write manifest.csv
        cols = ["slug", "source", "revision", "kept_before_v3", "kept", "total", "license", "agentic"]
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in manifest:
            w.writerow(r)
        with fs.open(f"{v3_root}/manifest.csv", "wb") as f:
            f.write(buf.getvalue().encode("utf-8"))

        # Print diff summary
        print("\n=== V3 MERGE SUMMARY ===")
        print(f"Total rows: {v2_tbl.num_rows} -> {merged.num_rows} ({merged.num_rows - v2_tbl.num_rows:+d}), size={size_mb:.1f} MB")
        for slug in sorted(set(before_counts) | set(after_counts)):
            b = before_counts.get(slug, 0)
            a = after_counts.get(slug, 0)
            if a != b or slug in replace_slugs or slug in env_overrides:
                print(f"  {slug:55s} before={b:6d} -> after={a:6d} ({a - b:+6d}) total={by_slug.get(slug, {}).get('total', '?')}")
        log.info("=== MERGE_V3_DONE in %.1fs ===", time.time() - t0)


if __name__ == "__main__":
    main()
