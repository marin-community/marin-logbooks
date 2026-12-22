#!/usr/bin/env python3
"""Patch swe_rebench_v2_1 rows in 20261217-v2/seed_tasks.parquet to preserve binary
setup_files/taskcompendium-source-input.zlib (and all inline files <= 2MB) as base64:."""
from __future__ import annotations

import base64
import json
import logging
import os
import tempfile
from pathlib import Path

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("patch_swe_rebench_zlib")

V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"
SWE_REPO = "open-athena/swe-rebench-v2-1-repaired-release-20261211-v1"
SWE_REV = "2e60e03b38381e916f7a57c05b25e4ce5d98de9c"


def read_secret(name: str) -> str:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return os.environ.get(name, "").strip()


def extract_swe_inline_files(needed_ids: set[str], hf_token: str | None) -> dict[str, dict[str, str]]:
    lp = hf_hub_download(SWE_REPO, "tasks.parquet", revision=SWE_REV, repo_type="dataset", token=hf_token)
    pf = pq.ParquetFile(lp)
    out: dict[str, dict[str, str]] = {}
    for rg in range(pf.num_row_groups):
        if len(out) >= len(needed_ids):
            break
        tbl = pf.read_row_group(rg, columns=["path", "task_spec"])
        for p, s in zip(tbl["path"].to_pylist(), tbl["task_spec"].to_pylist()):
            if p not in needed_ids:
                continue
            spec = json.loads(s)
            fmap: dict[str, str] = {}
            # Check docker_build files and all resource buckets
            db = (spec.get("environment_requirements") or {}).get("docker_build") or {}
            buckets = [db.get("files") or []]
            res = spec.get("resources") or {}
            if isinstance(res, dict):
                for b in ("all", "worker", "verifier"):
                    buckets.append(res.get(b) or [])
            for items in buckets:
                for it in items:
                    rp = it.get("path") or ""
                    src = it.get("source") or {}
                    b64 = src.get("content_base64") or ""
                    if not rp or not b64:
                        continue
                    raw = base64.b64decode(b64)
                    if len(raw) > 2 * 1024 * 1024:
                        continue
                    try:
                        fmap[rp] = raw.decode("utf-8")
                    except UnicodeDecodeError:
                        fmap[rp] = "base64:" + b64
            if fmap:
                out[p] = fmap
    log.info("Extracted inline files (with binary base64) for %d/%d swe_rebench_v2_1 rows", len(out), len(needed_ids))
    return out


def main() -> None:
    hf_token = read_secret("HF_TOKEN") or None
    fs, root = fsspec.core.url_to_fs(V2_S3)
    root = root.rstrip("/")

    with tempfile.TemporaryDirectory(prefix="patch_swe_") as td:
        local_in = Path(td) / "in.parquet"
        local_out = Path(td) / "out.parquet"
        fs.get_file(f"{root}/seed_tasks.parquet", str(local_in))

        tid_col = pq.read_table(local_in, columns=["TASK_ID"])["TASK_ID"].to_pylist()
        swe_ids = {tid.split(":", 1)[1] for tid in tid_col if tid.startswith("swe_rebench_v2_1:")}
        del tid_col
        swe_files = extract_swe_inline_files(swe_ids, hf_token)

        tbl = pq.read_table(local_in)
        cols = {name: tbl[name].to_pylist() for name in tbl.column_names}
        patched = 0
        for i, tid in enumerate(cols["TASK_ID"]):
            if tid.startswith("swe_rebench_v2_1:"):
                raw_id = tid.split(":", 1)[1]
                fmap = swe_files.get(raw_id)
                if fmap:
                    cols["ENVIRONMENT_FILES"][i] = json.dumps(fmap, ensure_ascii=False)
                    patched += 1

        out_tbl = pa.table(cols, schema=tbl.schema)
        pq.write_table(out_tbl, local_out, compression="zstd", row_group_size=10000)
        fs.put_file(str(local_out), f"{root}/seed_tasks.parquet")
        log.info("PATCH_SWE_OK patched=%d rows=%d", patched, len(cols["TASK_ID"]))


if __name__ == "__main__":
    main()
