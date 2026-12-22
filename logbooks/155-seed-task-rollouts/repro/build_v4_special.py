#!/usr/bin/env python3
"""Build v4 grown special shards (up to 20,000 rows each, preserving all v3 fixes):
- ccore/ThreeJS-3D-Scenes-v2 (all available ~5,595)
- xlangai/CUA-Gym (all available ~10,910 with task.json + initial_setup + reward.py + CUA_DOCKERFILE)
- FACET-Terminal/FACET-Terminal-Tasks-6k (all available ~6,020 with per-task Dockerfile + task_file/ + tests/test.sh)
Writes to s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4-build/special_shards/."""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import random
import re
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd
from huggingface_hub import HfApi, hf_hub_download

CUA_DOCKERFILE = """FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
    python3 python3-pip xvfb x11-utils xdotool scrot imagemagick \\
    libreoffice-calc libreoffice-writer libreoffice-impress \\
    poppler-utils pdftk-java gimp git curl wget ca-certificates \\
    fonts-dejavu-core unzip jq \\
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir openpyxl python-docx python-pptx pypdf Pillow pandas numpy requests
RUN useradd -m -s /bin/bash user && mkdir -p /home/user/Desktop /home/user/task_bundle && chown -R user:user /home/user
WORKDIR /home/user
"""

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("build_v4_special")

SEED = 20261217
CAP = 20000
OUT_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v4-build/special_shards"

SCHEMA = pa.schema([
    ("TASK", pa.string()),
    ("SOURCE", pa.string()),
    ("MODEL", pa.string()),
    ("HARNESS", pa.string()),
    ("RESPONSE", pa.string()),
    ("GRADER", pa.string()),
    ("LICENSE", pa.string()),
    ("TASK_ID", pa.string()),
    ("BACKEND", pa.string()),
    ("REVISION", pa.string()),
    ("ENVIRONMENT", pa.string()),
    ("ENVIRONMENT_FILES", pa.string()),
    ("WORKDIR", pa.string()),
])


def rng_for(slug: str) -> random.Random:
    return random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:v4:{slug}".encode()).digest()[:8], "big"))


def save_shard(fs: Any, root: str, slug: str, rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    tbl = pa.Table.from_pylist(rows, schema=SCHEMA)
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / f"{slug}.parquet"
        pq.write_table(tbl, lp, compression="zstd", row_group_size=2000)
        fs.put_file(str(lp), f"{root}/{slug}.parquet")
    with fs.open(f"{root}/{slug}.meta.json", "wb") as f:
        f.write(json.dumps(meta, indent=2).encode("utf-8"))
    log.info("Saved shard %s: kept=%d total_upstream=%s", slug, len(rows), meta.get("total_upstream"))


def build_threejs_all(api: HfApi) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repo = "ccore/ThreeJS-3D-Scenes-v2"
    rev = api.dataset_info(repo).sha
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=rev) if f.endswith(".parquet"))
    all_rows = []
    for pf in files:
        lp = hf_hub_download(repo, pf, repo_type="dataset", revision=rev)
        t = pq.read_table(lp)
        all_rows.extend(t.to_pylist())
    total = len(all_rows)
    usable = []
    for i, r in enumerate(all_rows):
        msgs = r.get("messages") or []
        user_txt = ""
        asst_txt = ""
        if isinstance(msgs, list):
            for m in msgs:
                if isinstance(m, dict):
                    role = str(m.get("role", "")).lower()
                    content = str(m.get("content", "") or "").strip()
                    if role == "user" and content and not user_txt:
                        user_txt = content
                    elif role == "assistant" and content and not asst_txt:
                        asst_txt = content
        if not user_txt:
            user_txt = str(r.get("prompt") or r.get("instruction") or r.get("description") or "").strip()
        if not user_txt:
            continue
        usable.append((i, user_txt, asst_txt))
    rng = rng_for("ccore_threejs_3d_scenes_v2")
    if len(usable) > CAP:
        usable = [usable[i] for i in sorted(rng.sample(range(len(usable)), CAP))]
    rows = []
    for idx, (orig_i, u, a) in enumerate(usable):
        rows.append({
            "TASK": u,
            "SOURCE": repo,
            "MODEL": "",
            "HARNESS": "",
            "RESPONSE": "",
            "GRADER": json.dumps({
                "type": "threejs_render_and_judge",
                "reference_code_preview": a[:4000] if a else "",
                "rubric": "Render Three.js scene in headless Chrome (puppeteer + SwiftShader) with zero runtime errors and verify visual fidelity against prompt.",
            }, ensure_ascii=False),
            "LICENSE": "apache-2.0",
            "TASK_ID": f"ccore_threejs_3d_scenes_v2:{orig_i}",
            "BACKEND": "none",
            "REVISION": rev,
            "ENVIRONMENT": "",
            "ENVIRONMENT_FILES": "",
            "WORKDIR": "",
        })
    return rows, {"slug": "ccore_threejs_3d_scenes_v2", "source": repo, "total_upstream": total, "kept": len(rows), "revision": rev}


def build_cuagym_all(api: HfApi) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repo = "xlangai/CUA-Gym"
    rev = api.dataset_info(repo).sha
    pq_p = hf_hub_download(repo, "data/tasks.parquet", repo_type="dataset", revision=rev)
    tar_zst = hf_hub_download(repo, "artifacts/cua_gym_tasks_v1.tar.zst", repo_type="dataset", revision=rev)
    tbl = pq.read_table(pq_p)
    total = tbl.num_rows
    rng = rng_for("xlangai_cua_gym")
    picked_idxs = sorted(rng.sample(range(total), min(CAP, total)))
    wanted_meta = {}
    for rank, i in enumerate(picked_idxs):
        tid = tbl["id"][i].as_py()
        wanted_meta[tid] = {
            "rank": rank,
            "instruction": tbl["instruction"][i].as_py(),
            "app_type": tbl["app_type"][i].as_py(),
            "app_family": tbl["app_family"][i].as_py(),
        }

    bundles: dict[str, dict[str, bytes]] = {}
    dctx = zstd.ZstdDecompressor()
    with open(tar_zst, "rb") as fh:
        with dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|*") as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    base = os.path.basename(m.name)
                    if base.startswith("._"):
                        continue
                    parts = m.name.strip("./").split("/")
                    tid = parts[0]
                    if tid in wanted_meta:
                        fobj = tf.extractfile(m)
                        if fobj:
                            bundles.setdefault(tid, {})["/".join(parts[1:])] = fobj.read()

    rows = []
    for tid, meta in sorted(wanted_meta.items(), key=lambda kv: kv[1]["rank"]):
        b = bundles.get(tid, {})
        reward_py = b.get("reward.py", b"").decode("utf-8", errors="replace")
        env_files: dict[str, str] = {}
        for rel, data in b.items():
            if rel == "reward.py":
                continue
            if len(data) <= 250_000:
                try:
                    env_files[f"/home/user/task_bundle/{rel}"] = data.decode("utf-8")
                except UnicodeDecodeError:
                    env_files[f"/home/user/task_bundle/{rel}"] = "base64:" + base64.b64encode(data).decode("ascii")
        rows.append({
            "TASK": str(meta["instruction"] or ""),
            "SOURCE": repo,
            "MODEL": "",
            "HARNESS": "pi" if meta["rank"] % 2 == 0 else "opencode",
            "RESPONSE": "",
            "GRADER": json.dumps({"type": "cua_gym_reward_py", "app_family": meta["app_family"], "app_type": meta["app_type"], "reward_py": reward_py}, ensure_ascii=False),
            "LICENSE": "cc-by-4.0",
            "TASK_ID": f"xlangai_cua_gym:{tid}",
            "BACKEND": "daytona:data",
            "REVISION": rev,
            "ENVIRONMENT": CUA_DOCKERFILE,
            "ENVIRONMENT_FILES": json.dumps(env_files, ensure_ascii=False),
            "WORKDIR": "/home/user",
        })
    return rows, {"slug": "xlangai_cua_gym", "source": repo, "total_upstream": total, "kept": len(rows), "revision": rev}


def build_facet_all(api: HfApi) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    repo = "FACET-Terminal/FACET-Terminal-Tasks-6k"
    rev = "b2d02645932e3989c8332a41e57d0f0855de7002"
    slug = "facet_terminal_facet_terminal_facet_terminal_tasks_6k"
    pq_files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset", revision=rev) if f.endswith(".parquet"))
    all_rows: list[dict[str, Any]] = []
    for pf in pq_files:
        lp = hf_hub_download(repo, pf, repo_type="dataset", revision=rev)
        all_rows.extend(pq.read_table(lp).to_pylist())
    total = len(all_rows)
    kept_src = sorted(all_rows, key=lambda r: str(r.get("task_id", "")))[:CAP]
    rows = []
    for i, r in enumerate(kept_src):
        rows.append({
            "TASK": str(r.get("instruction") or ""),
            "SOURCE": f"FACET-Terminal:{repo}",
            "MODEL": "",
            "HARNESS": "pi" if i % 2 == 0 else "opencode",
            "RESPONSE": "",
            "GRADER": json.dumps({"type": "facet_terminal_test_sh", "tests": r.get("tests")}, ensure_ascii=False),
            "LICENSE": "apache-2.0",
            "TASK_ID": f"{slug}:{r['task_id']}",
            "BACKEND": "daytona:data",
            "REVISION": rev,
            "ENVIRONMENT": str(r.get("dockerfile") or ""),
            "ENVIRONMENT_FILES": json.dumps({
                "hf_repo": repo,
                "revision": rev,
                "zip_file": "FACET-Terminal-Tasks.zip",
                "archive_path": r.get("archive_path"),
                "environment_files": r.get("environment_files"),
            }, ensure_ascii=False),
            "WORKDIR": "/task_file",
        })
    return rows, {"slug": slug, "source": f"FACET-Terminal:{repo}", "total_upstream": total, "kept": len(rows), "revision": rev}


def main() -> None:
    api = HfApi()
    fs, root = fsspec.core.url_to_fs(OUT_S3)
    root = root.rstrip("/")
    fs.makedirs(root, exist_ok=True)
    report = []
    for slug, builder in [
        ("ccore_threejs_3d_scenes_v2", build_threejs_all),
        ("xlangai_cua_gym", build_cuagym_all),
        ("facet_terminal_facet_terminal_facet_terminal_tasks_6k", build_facet_all),
    ]:
        if fs.exists(f"{root}/{slug}.parquet") and fs.exists(f"{root}/{slug}.meta.json"):
            meta = json.loads(fs.cat_file(f"{root}/{slug}.meta.json"))
            log.info("Skipping already-built %s (kept=%s)", slug, meta.get("kept"))
            report.append(meta)
            continue
        t0 = time.time()
        rows, meta = builder(api)
        meta["elapsed_s"] = round(time.time() - t0, 1)
        save_shard(fs, root, meta["slug"], rows, meta)
        report.append(meta)
    with fs.open(f"{root}/special_report.json", "wb") as f:
        f.write(json.dumps(report, indent=2).encode("utf-8"))
    log.info("=== BUILD_V4_SPECIAL_DONE %s ===", [(m["slug"], m["kept"]) for m in report])


if __name__ == "__main__":
    main()
