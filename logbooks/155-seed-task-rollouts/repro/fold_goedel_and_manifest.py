#!/usr/bin/env python3
"""Fold partner's goedel_v3 patched parquet (238,452 rows) into 20261217-v2/seed_tasks.parquet
and recompute manifest.json + manifest.csv row counts & env coverage to match exactly."""
from __future__ import annotations

import csv
import json
import logging
import tempfile
from collections import Counter
from pathlib import Path

import fsspec
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fold_goedel")

SRC_PQ = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2-goedel/seed_tasks.parquet"
V2_ROOT = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"


def main() -> None:
    fs, src_path = fsspec.core.url_to_fs(SRC_PQ)
    _, v2_dir = fsspec.core.url_to_fs(V2_ROOT)
    v2_dir = v2_dir.rstrip("/")

    with tempfile.TemporaryDirectory(prefix="fold_goedel_") as td:
        local_pq = Path(td) / "seed_tasks.parquet"
        log.info("Downloading %s ...", SRC_PQ)
        fs.get_file(src_path, str(local_pq))
        tbl = pq.read_table(local_pq)
        n = tbl.num_rows
        log.info("Loaded staged parquet: rows=%d cols=%s", n, tbl.column_names)
        assert n == 238452, f"Expected 238452 rows, got {n}"

        tids = tbl["TASK_ID"].to_pylist()
        harnesses = tbl["HARNESS"].to_pylist()
        envs = tbl["ENVIRONMENT"].to_pylist()
        backs = tbl["BACKEND"].to_pylist()

        kept_by_slug: Counter[str] = Counter()
        pi_by_slug: Counter[str] = Counter()
        oc_by_slug: Counter[str] = Counter()
        env_ok_by_slug: Counter[str] = Counter()

        for tid, h, e, b in zip(tids, harnesses, envs, backs):
            slug = tid.split(":", 1)[0]
            kept_by_slug[slug] += 1
            if h == "pi":
                pi_by_slug[slug] += 1
            elif h == "opencode":
                oc_by_slug[slug] += 1
            if b == "daytona:data" and e and '"type": "missing"' not in e:
                env_ok_by_slug[slug] += 1

        assert kept_by_slug["goedel_v3"] == 335, f"Expected 335 goedel_v3, got {kept_by_slug['goedel_v3']}"
        assert kept_by_slug["harness_hub_ultracyber"] == 669, f"Expected 669 ultracyber, got {kept_by_slug['harness_hub_ultracyber']}"

        # Write canonical v2 parquet with row_group_size=10000
        out_pq = Path(td) / "v2_out.parquet"
        pq.write_table(tbl, out_pq, compression="zstd", row_group_size=10000)
        size_mb = out_pq.stat().st_size / (1024 * 1024)
        log.info("Uploading canonical v2 parquet (%.1f MB) to %s/seed_tasks.parquet ...", size_mb, V2_ROOT)
        fs.put_file(str(out_pq), f"{v2_dir}/seed_tasks.parquet")

        # Update manifest.json & manifest.csv
        manifest = json.loads(fs.cat_file(f"{v2_dir}/manifest.json").decode("utf-8"))
        for rec in manifest:
            slug = rec["slug"]
            if slug in kept_by_slug:
                rec["kept"] = kept_by_slug[slug]
                rec["pi_rows"] = pi_by_slug[slug]
                rec["opencode_rows"] = oc_by_slug[slug]
                if "env_rows_with_spec" in rec or rec.get("agentic"):
                    rec["env_rows_with_spec"] = env_ok_by_slug[slug]
                if slug == "goedel_v3":
                    rec["notes"] = (
                        "goedel_v3 rows were rebuilt: the frozen Lean theorem is in TASK "
                        "(## Lean 4 Theorem Signature) for the 335 rows that carried one; "
                        "4,665 rows without any statement were dropped."
                    )
                elif slug == "harness_hub_ultracyber":
                    rec["notes"] = (
                        "Filtered to 669 executable rows with digest-pinned public Docker Hub images; "
                        "4,331 imageless rows from upstream data/train.jsonl were dropped."
                    )

        fs.pipe_file(f"{v2_dir}/manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))

        # Rewrite manifest.csv
        csv_path = Path(td) / "manifest.csv"
        fieldnames = list(manifest[0].keys())
        for rec in manifest:
            for k in rec:
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for rec in manifest:
                w.writerow(rec)
        fs.put_file(str(csv_path), f"{v2_dir}/manifest.csv")
        log.info("FOLD_GOEDEL_OK rows=%d size_mb=%.1f goedel_v3=%d ultracyber=%d", n, size_mb, kept_by_slug["goedel_v3"], kept_by_slug["harness_hub_ultracyber"])


if __name__ == "__main__":
    main()
