#!/usr/bin/env python3
"""Patch 20261217-v2/seed_tasks.parquet with fixes for:
1. ccore_threejs_3d_scenes_v2: render full prompt from `messages` (system+user), not just `title`.
2. ai_and_termgrade_environments: swap local `FROM dsbase-venv312:local` -> `FROM python:3.12-slim`.
3. math_tir: public python:3.12-slim + sympy/numpy/scipy/mpmath Dockerfile (replacing private ghcr.io image).
4. birdsql_six_gym_sqlite, birdsql_six_gym_pg_1_5, spreadsheet_rl_spreadsheet_rl,
   litefold_retroenv_curated, silicon_evol_silicongym_data, baidu_frontier_research_officerl_500:
   minimal public Dockerfiles matching each source's documented runtime.
5. openswe_oss: mark pullable_from_daytona_data=false accurately.
"""
from __future__ import annotations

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
from huggingface_hub import HfApi, hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("patch_v2_fixes")

V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"

MINIMAL_DOCKERFILES: dict[str, tuple[str, str, str]] = {
    # slug -> (base_image, workdir, dockerfile)
    "math_tir": (
        "python:3.12-slim",
        "/workspace",
        "FROM python:3.12-slim\n"
        "RUN pip install --no-cache-dir sympy numpy scipy mpmath\n"
        "WORKDIR /workspace\n",
    ),
    "birdsql_six_gym_sqlite": (
        "python:3.12-slim",
        "/workspace",
        "FROM python:3.12-slim\n"
        "RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends sqlite3 && rm -rf /var/lib/apt/lists/*\n"
        "WORKDIR /workspace\n",
    ),
    "birdsql_six_gym_pg_1_5": (
        "postgres:16",
        "/workspace",
        "FROM postgres:16\n"
        "RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends python3 python3-pip && rm -rf /var/lib/apt/lists/*\n"
        "WORKDIR /workspace\n",
    ),
    "spreadsheet_rl_spreadsheet_rl": (
        "python:3.12-slim",
        "/workspace",
        "FROM python:3.12-slim\n"
        "RUN pip install --no-cache-dir openpyxl pandas xlrd\n"
        "WORKDIR /workspace\n",
    ),
    "litefold_retroenv_curated": (
        "python:3.12-slim",
        "/workspace",
        "FROM python:3.12-slim\n"
        "RUN pip install --no-cache-dir rdkit\n"
        "WORKDIR /workspace\n",
    ),
    "silicon_evol_silicongym_data": (
        "ubuntu:22.04",
        "/workspace",
        "FROM ubuntu:22.04\n"
        "RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends iverilog verilator python3 && rm -rf /var/lib/apt/lists/*\n"
        "WORKDIR /workspace\n",
    ),
    "baidu_frontier_research_officerl_500": (
        "python:3.12-slim",
        "/workspace",
        "FROM python:3.12-slim\n"
        "RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libreoffice && rm -rf /var/lib/apt/lists/* \\\n"
        "    && pip install --no-cache-dir python-docx openpyxl python-pptx pypdf\n"
        "WORKDIR /workspace\n",
    ),
}


def read_secret(name: str) -> str:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    return os.environ.get(name, "").strip()


def load_threejs_prompts(hf_token: str | None) -> dict[str, str]:
    """Load full system+user prompts from ccore/ThreeJS-3D-Scenes-v2 keyed by row id."""
    api = HfApi(token=hf_token)
    files = sorted(f for f in api.list_repo_files("ccore/ThreeJS-3D-Scenes-v2", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet"))
    prompts: dict[str, str] = {}
    for f in files:
        lp = hf_hub_download("ccore/ThreeJS-3D-Scenes-v2", f, repo_type="dataset", token=hf_token)
        tbl = pq.read_table(lp, columns=["id", "title", "messages"])
        for row in tbl.to_pylist():
            rid = str(row["id"])
            title = str(row.get("title") or "").strip()
            msgs = row.get("messages")
            if isinstance(msgs, str):
                try:
                    msgs = json.loads(msgs)
                except Exception:
                    msgs = []
            parts: list[str] = []
            if title:
                parts.append(f"# {title}")
            if isinstance(msgs, list):
                for m in msgs:
                    if isinstance(m, dict) and m.get("role") in ("system", "user"):
                        c = str(m.get("content") or "").strip()
                        if c:
                            parts.append(f"[{m['role'].upper()}]\n{c}")
            if parts:
                prompts[rid] = "\n\n".join(parts)
    log.info("Loaded %d full prompts for ccore/ThreeJS-3D-Scenes-v2", len(prompts))
    return prompts


def main() -> None:
    hf_token = read_secret("HF_TOKEN") or None
    threejs_prompts = load_threejs_prompts(hf_token)

    fs, root = fsspec.core.url_to_fs(V2_S3)
    root = root.rstrip("/")

    with tempfile.TemporaryDirectory(prefix="patch_v2_") as td:
        local_in = Path(td) / "in.parquet"
        local_out = Path(td) / "out.parquet"
        log.info("Downloading %s/seed_tasks.parquet ...", V2_S3)
        fs.get_file(f"{root}/seed_tasks.parquet", str(local_in))
        tbl = pq.read_table(local_in)
        cols = {name: tbl[name].to_pylist() for name in tbl.column_names}
        n = len(cols["TASK_ID"])
        log.info("Loaded %d rows, %d columns", n, len(cols))

        counts: dict[str, int] = {}
        for i in range(n):
            tid = cols["TASK_ID"][i]
            slug, _, raw_id = tid.partition(":")

            if slug == "ccore_threejs_3d_scenes_v2":
                new_prompt = threejs_prompts.get(raw_id)
                if new_prompt:
                    cols["TASK"][i] = new_prompt
                    counts[slug] = counts.get(slug, 0) + 1

            elif slug == "ai_and_termgrade_environments":
                env_str = cols["ENVIRONMENT"][i]
                if env_str:
                    env = json.loads(env_str)
                    df = env.get("dockerfile") or ""
                    if "FROM dsbase-venv312:local" in df:
                        df = df.replace("FROM dsbase-venv312:local", "FROM python:3.12-slim")
                        env["dockerfile"] = df
                        env["image"] = "python:3.12-slim"
                        env["pullable_from_daytona_data"] = True
                        env["notes"] = "upstream Dockerfile with local base dsbase-venv312:local swapped to public python:3.12-slim"
                        cols["ENVIRONMENT"][i] = json.dumps(env, ensure_ascii=False)
                        counts[slug] = counts.get(slug, 0) + 1

            elif slug in MINIMAL_DOCKERFILES:
                base_img, wd, df = MINIMAL_DOCKERFILES[slug]
                env = {
                    "type": "dockerfile",
                    "image": base_img,
                    "dockerfile": df,
                    "setup": None,
                    "pullable_from_daytona_data": True,
                    "notes": f"public runtime Dockerfile synthesized from source requirements ({base_img})",
                }
                cols["ENVIRONMENT"][i] = json.dumps(env, ensure_ascii=False)
                cols["WORKDIR"][i] = wd
                counts[slug] = counts.get(slug, 0) + 1

            elif slug == "openswe_oss":
                env_str = cols["ENVIRONMENT"][i]
                if env_str:
                    env = json.loads(env_str)
                    env["pullable_from_daytona_data"] = False
                    env["notes"] = "local-only base tag atlas-openswe-native-environment not pullable from Daytona DATA"
                    cols["ENVIRONMENT"][i] = json.dumps(env, ensure_ascii=False)
                    counts[slug] = counts.get(slug, 0) + 1

        log.info("Patched row counts: %s", counts)
        out_tbl = pa.table(cols, schema=tbl.schema)
        pq.write_table(out_tbl, local_out, compression="zstd", row_group_size=10000)
        size_mb = local_out.stat().st_size / (1024 * 1024)
        log.info("Wrote patched parquet (%.1f MB, row_group_size=10000); uploading to S3...", size_mb)
        fs.put_file(str(local_out), f"{root}/seed_tasks.parquet")
        log.info("PATCH_V2_OK rows=%d size_mb=%.1f patched=%s", n, size_mb, counts)


if __name__ == "__main__":
    main()
