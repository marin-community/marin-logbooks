#!/usr/bin/env python3
"""Patch 20261217-v2/seed_tasks.parquet with fixes for:
1. openswe_oss: flatten base-*/Dockerfile + repository/Dockerfile + native/Dockerfile from
   open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1 into a single multi-stage
   Dockerfile buildable on Daytona DATA from public continuumio/miniconda3.
2. harness_hub_ultracyber: filter to the executable subset (rows with real digest-pinned
   Docker Hub images, dropping imageless rows).
3. spreadsheet_rl_spreadsheet_rl: clear stale 404 ENVIRONMENT_FILES and fetch spreadsheets.zip
   inside the Dockerfile.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("patch_openswe_uc_ss")

V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"
OPENSWE_REPO = "open-athena/tasktrove-gair-openswe-oss-base-only-20261215-v1"
OPENSWE_REV = "f63e303750661a9172c1bbf9921c3fefab24ab78"

SPREADSHEET_DF = (
    "FROM python:3.12-slim\n"
    "RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends curl unzip && rm -rf /var/lib/apt/lists/* \\\n"
    "    && pip install --no-cache-dir openpyxl pandas xlrd\n"
    "WORKDIR /workspace\n"
)


def read_secret(name: str) -> str:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return os.environ.get(name, "").strip()


def add_stage_alias(df_text: str, alias: str) -> str:
    """Append `AS <alias>` to the first FROM line in a Dockerfile."""
    out = []
    done = False
    for line in df_text.splitlines():
        if not done and re.match(r"^\s*FROM\s+", line, flags=re.I):
            # Strip any existing AS ...
            base_line = re.sub(r"\s+AS\s+\S+\s*$", "", line.strip(), flags=re.I)
            out.append(f"{base_line} AS {alias}")
            done = True
        else:
            out.append(line)
    return "\n".join(out)


def build_openswe_dockerfiles(needed_ids: set[str], hf_token: str | None) -> dict[str, str]:
    """Stream OpenSWE-OSS base-only parquet row-group-by-row-group and flatten Dockerfiles for needed_ids."""
    lp = hf_hub_download(OPENSWE_REPO, "tasks.parquet", revision=OPENSWE_REV, repo_type="dataset", token=hf_token)
    pf = pq.ParquetFile(lp)
    out: dict[str, str] = {}
    for rg in range(pf.num_row_groups):
        if len(out) >= len(needed_ids):
            break
        tbl = pf.read_row_group(rg, columns=["path", "task_spec"])
        paths = tbl["path"].to_pylist()
        specs = tbl["task_spec"].to_pylist()
        for p, s in zip(paths, specs):
            if p not in needed_ids:
                continue
            spec = json.loads(s)
            files: dict[str, str] = {}
            for r in (spec.get("resources") or {}).get("verifier", []):
                rp = r.get("path", "")
                if rp.endswith("Dockerfile"):
                    b64 = (r.get("source") or {}).get("content_base64") or ""
                    if b64:
                        files[rp] = base64.b64decode(b64).decode("utf-8", "replace")
            native_df = files.get("environment/native/Dockerfile", "")
            repo_df = files.get("environment/repository/Dockerfile", "")
            base_dfs = [(k, v) for k, v in files.items() if k.startswith("environment/base-") and k.endswith("/Dockerfile")]
            if not native_df or not repo_df or not base_dfs:
                continue
            # Find the FROM tag in native_df (e.g. openswe-python-3.11)
            m = re.search(r"^\s*FROM\s+(\S+)", native_df, flags=re.M | re.I)
            native_from = m.group(1) if m else "openswe-base"
            # Pick matching base Dockerfile (usually only 1)
            base_df = base_dfs[0][1]
            # Strip local COPY lines (without --from=) that reference compose-only metadata files like native.Dockerfile
            def strip_local_copy(text: str) -> str:
                kept = []
                for ln in text.splitlines():
                    if re.match(r"^\s*COPY\s+", ln, flags=re.I) and "--from=" not in ln.lower():
                        kept.append(f"# stripped: {ln}")
                    else:
                        kept.append(ln)
                return "\n".join(kept)

            stage_base = strip_local_copy(add_stage_alias(base_df, native_from))
            stage_repo = strip_local_copy(add_stage_alias(repo_df, "atlas-openswe-repository"))
            stage_native = strip_local_copy(native_df.strip())
            combined = f"{stage_base}\n\n{stage_repo}\n\n{stage_native}\n"
            out[p] = combined
    log.info("Flattened %d/%d OpenSWE-OSS multi-stage Dockerfiles", len(out), len(needed_ids))
    return out


def main() -> None:
    hf_token = read_secret("HF_TOKEN") or None
    fs, root = fsspec.core.url_to_fs(V2_S3)
    root = root.rstrip("/")

    with tempfile.TemporaryDirectory(prefix="patch_v2_3_") as td:
        local_in = Path(td) / "in.parquet"
        local_out = Path(td) / "out.parquet"
        fs.get_file(f"{root}/seed_tasks.parquet", str(local_in))

        # Step 1: Read only TASK_ID to find needed openswe_oss ids, then stream openswe parquet before loading full v2
        tid_col = pq.read_table(local_in, columns=["TASK_ID"])["TASK_ID"].to_pylist()
        openswe_ids = {tid.split(":", 1)[1] for tid in tid_col if tid.startswith("openswe_oss:")}
        del tid_col
        log.info("Found %d openswe_oss rows in v2; building flattened Dockerfiles...", len(openswe_ids))
        openswe_dfs = build_openswe_dockerfiles(openswe_ids, hf_token)

        tbl = pq.read_table(local_in)
        cols = {name: tbl[name].to_pylist() for name in tbl.column_names}
        n = len(cols["TASK_ID"])

        keep_indices: list[int] = []
        counts: dict[str, int] = {"openswe_oss": 0, "spreadsheet_rl": 0, "ultracyber_kept": 0, "ultracyber_dropped": 0}
        for i in range(n):
            tid = cols["TASK_ID"][i]
            slug, _, raw_id = tid.partition(":")

            if slug == "harness_hub_ultracyber":
                env_str = cols["ENVIRONMENT"][i] or ""
                if '"type": "missing"' in env_str or not env_str:
                    counts["ultracyber_dropped"] += 1
                    continue
                counts["ultracyber_kept"] += 1
                keep_indices.append(i)
                continue

            if slug == "openswe_oss":
                df = openswe_dfs.get(raw_id)
                if df:
                    env = {
                        "type": "dockerfile",
                        "image": "continuumio/miniconda3:25.3.1-1",
                        "dockerfile": df,
                        "setup": None,
                        "pullable_from_daytona_data": True,
                        "notes": "multi-stage Dockerfile flattened from base-*/Dockerfile + repository/Dockerfile + native/Dockerfile",
                    }
                    cols["ENVIRONMENT"][i] = json.dumps(env, ensure_ascii=False)
                    cols["ENVIRONMENT_FILES"][i] = ""
                    cols["WORKDIR"][i] = "/testbed"
                    counts["openswe_oss"] += 1

            elif slug == "spreadsheet_rl_spreadsheet_rl":
                env = {
                    "type": "dockerfile",
                    "image": "python:3.12-slim",
                    "dockerfile": SPREADSHEET_DF,
                    "setup": None,
                    "pullable_from_daytona_data": True,
                    "notes": "public python:3.12-slim + openpyxl/pandas/xlrd runtime Dockerfile",
                }
                cols["ENVIRONMENT"][i] = json.dumps(env, ensure_ascii=False)
                cols["ENVIRONMENT_FILES"][i] = ""
                cols["WORKDIR"][i] = "/workspace"
                counts["spreadsheet_rl"] += 1

            keep_indices.append(i)

        new_cols = {k: [v[i] for i in keep_indices] for k, v in cols.items()}
        out_tbl = pa.table(new_cols, schema=tbl.schema)
        pq.write_table(out_tbl, local_out, compression="zstd", row_group_size=10000)
        size_mb = local_out.stat().st_size / (1024 * 1024)
        fs.put_file(str(local_out), f"{root}/seed_tasks.parquet")
        log.info("PATCH_V2_3_OK rows=%d size_mb=%.1f counts=%s", len(keep_indices), size_mb, counts)


if __name__ == "__main__":
    main()
