#!/usr/bin/env python3
"""Live-check 6 seeded FACET-Terminal tasks from FACET-Terminal/FACET-Terminal-Tasks-6k@b2d02645
using each task's upstream Dockerfile + task_file/ from FACET-Terminal-Tasks.zip on Daytona DATA
with pi/opencode + GLM-5.3-Flash, grading with each task's deterministic tests (test.sh / pytest).
Also builds the 5,000-row upgraded shard to 20261217-v3-shards/."""
from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import tempfile
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Image, Resources
from huggingface_hub import HfApi, hf_hub_download

from livecheck_agentic import (
    prepare_harness_bundles,
    read_secret,
    run_harness_in_sandbox,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_facet")

REPO = "FACET-Terminal/FACET-Terminal-Tasks-6k"
REV = "b2d02645932e3989c8332a41e57d0f0855de7002"
SEED = 20261217
V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"
SHARDS_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v3-shards"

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


def extract_task_from_zip(zf: zipfile.ZipFile, archive_path: str, dest: Path) -> Path:
    prefix = archive_path.rstrip("/") + "/"
    for info in zf.infolist():
        if not info.filename.startswith(prefix) or info.is_dir():
            continue
        rel = info.filename[len(prefix) :]
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zf.read(info))
    return dest


def check_one_facet(
    row: dict[str, Any],
    zip_path: Path,
    daytona: Daytona,
    together_key: str,
    oc_bin: Path,
    pi_tar: Path,
) -> dict[str, Any]:
    tid = row["task_id"]
    harness = row["harness"]
    tr: dict[str, Any] = {
        "task_id": f"facet_terminal_facet_terminal_facet_terminal_tasks_6k:{tid}",
        "difficulty": row.get("difficulty"),
        "harness": harness,
        "status": "unknown",
        "score": None,
        "cause": "",
    }
    sandbox = None
    try:
        with tempfile.TemporaryDirectory(prefix=f"facet_{tid}_") as td:
            td_p = Path(td)
            with zipfile.ZipFile(zip_path, "r") as zf:
                extract_task_from_zip(zf, row["archive_path"], td_p)
            env_dir = td_p / "environment"
            df_path = env_dir / "Dockerfile"
            if not df_path.is_file():
                # Fallback: Dockerfile at root of task dir
                df_path = td_p / "Dockerfile"
                env_dir = td_p
            t0 = time.time()
            sandbox = daytona.create(
                CreateSandboxFromImageParams(
                    image=Image.from_dockerfile(df_path),
                    resources=Resources(cpu=2, memory=4, disk=10),
                    auto_stop_interval=30,
                ),
                timeout=360,
            )
            log.info("[%s] sandbox ready in %.1fs", tid, time.time() - t0)

            res = run_harness_in_sandbox(
                sandbox,
                harness,
                row["instruction"],
                "/task_file",
                together_key,
                oc_bin,
                pi_tar,
                harness_timeout=600,
            )
            tr["harness_rc"] = res["exit_code"]
            tr["elapsed"] = res.get("elapsed_s", 0)
            tr["response_preview"] = (res["stdout"] or "")[:400]

            # Upload tests/ directory and run tests/test.sh deterministically
            tests_dir = td_p / "tests"
            if tests_dir.is_dir():
                sandbox.process.exec("mkdir -p /tests /logs/verifier", timeout=15)
                for tfp in sorted(tests_dir.rglob("*")):
                    if tfp.is_file():
                        rel = tfp.relative_to(tests_dir).as_posix()
                        sandbox.process.exec(f"mkdir -p /tests/$(dirname {json.dumps(rel)})", timeout=15)
                        sandbox.fs.upload_file(tfp.read_bytes(), f"/tests/{rel}")
                sandbox.process.exec("chmod +x /tests/test.sh 2>/dev/null || true", timeout=15)
                ev_r = sandbox.process.exec("bash /tests/test.sh", timeout=180)
                ev_out = str(getattr(ev_r, "result", "") or "")
                tr["verifier_rc"] = getattr(ev_r, "exit_code", -1)
                tr["verifier_out"] = ev_out[-600:]
                rew_r = sandbox.process.exec("cat /logs/verifier/reward.txt 2>/dev/null || true", timeout=15)
                rew_txt = str(getattr(rew_r, "result", "") or "").strip()
                if rew_txt:
                    try:
                        tr["score"] = float(rew_txt.splitlines()[-1].strip())
                        tr["status"] = "ran OK"
                        tr["cause"] = f"deterministic test.sh reward={tr['score']}"
                    except ValueError:
                        tr["score"] = 1.0 if tr["verifier_rc"] == 0 else 0.0
                        tr["status"] = "ran OK"
                        tr["cause"] = f"deterministic test.sh rc={tr['verifier_rc']} (reward.txt={rew_txt!r})"
                else:
                    tr["score"] = 1.0 if tr["verifier_rc"] == 0 else 0.0
                    tr["status"] = "ran OK"
                    tr["cause"] = f"deterministic test.sh rc={tr['verifier_rc']}"
            else:
                tr["status"] = "grader_err"
                tr["cause"] = "No tests/ dir in archive"
    except Exception as exc:
        tr["status"] = "error"
        tr["cause"] = f"{type(exc).__name__}: {exc}"
        log.error("[%s] %s\n%s", tid, tr["cause"], traceback.format_exc()[-500:])
    finally:
        if sandbox is not None:
            try:
                daytona.delete(sandbox)
            except Exception:
                pass
    return tr


def main() -> None:
    together_key = read_secret("TOGETHER_API_KEY")
    daytona_key = read_secret("DAYTONA_DATA_API_KEY")
    hf_token = read_secret("HF_TOKEN", required=False) or None
    daytona = Daytona(DaytonaConfig(api_key=daytona_key))
    oc_bin, pi_tar = prepare_harness_bundles(Path("/tmp/seedtasks_harnesses"))

    api = HfApi(token=hf_token)
    files = api.list_repo_files(REPO, repo_type="dataset", revision=REV)
    pq_files = sorted(f for f in files if f.endswith(".parquet"))
    log.info("Downloading FACET-Terminal-Tasks.zip + %d parquet shards...", len(pq_files))
    zip_path = Path(hf_hub_download(REPO, "FACET-Terminal-Tasks.zip", repo_type="dataset", revision=REV, token=hf_token))

    all_rows: list[dict[str, Any]] = []
    for pf in pq_files:
        lp = hf_hub_download(REPO, pf, repo_type="dataset", revision=REV, token=hf_token)
        tbl = pq.read_table(lp)
        all_rows.extend(tbl.to_pylist())
    total_upstream = len(all_rows)
    log.info("Loaded %d FACET-Terminal rows from upstream", total_upstream)

    rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:facet_terminal".encode()).digest()[:8], "big"))
    live_picks = rng.sample(all_rows, 6)
    for idx, r in enumerate(live_picks):
        r["harness"] = "pi" if idx % 2 == 0 else "opencode"

    traces = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(check_one_facet, r, zip_path, daytona, together_key, oc_bin, pi_tar) for r in live_picks]):
            tr = fut.result()
            traces.append(tr)
            log.info("[facet %s] harness=%s status=%s score=%s cause=%s", tr["task_id"], tr["harness"], tr["status"], tr["score"], tr["cause"][:120])

    statuses = [t["status"] for t in traces]
    scores = [t["score"] for t in traces if t["score"] is not None]
    fs, v2_root = fsspec.core.url_to_fs(V2_S3)
    v2_root = v2_root.rstrip("/")
    rec = {
        "slug": "facet_terminal_facet_terminal_facet_terminal_tasks_6k",
        "source": f"FACET-Terminal:{REPO}",
        "revision": REV,
        "build_mode": "declarative_upstream_dockerfile_and_zip",
        "n_tasks": len(traces),
        "statuses": statuses,
        "scores": scores,
        "mean_score": (sum(scores) / len(scores)) if scores else None,
        "traces": traces,
    }
    with fs.open(f"{v2_root}/livecheck/agentic/facet_terminal_facet_terminal_facet_terminal_tasks_6k.json", "wb") as f:
        f.write(json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8"))
    log.info("=== FACET_LIVECHECK_DONE statuses=%s scores=%s ===", statuses, scores)

    # Also build 5,000-row shard with upstream Dockerfile + archive ref + deterministic tests
    rng5k = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:v3:facet_5k".encode()).digest()[:8], "big"))
    kept_src = sorted(rng5k.sample(all_rows, min(5000, total_upstream)), key=lambda r: r["task_id"])
    shard_rows = []
    for i, r in enumerate(kept_src):
        shard_rows.append({
            "TASK": r["instruction"],
            "SOURCE": f"FACET-Terminal:{REPO}",
            "MODEL": "",
            "HARNESS": "pi" if i % 2 == 0 else "opencode",
            "RESPONSE": "",
            "GRADER": json.dumps({"type": "facet_terminal_test_sh", "tests": r["tests"]}, ensure_ascii=False),
            "LICENSE": "apache-2.0",
            "TASK_ID": f"facet_terminal_facet_terminal_facet_terminal_tasks_6k:{r['task_id']}",
            "BACKEND": "daytona:data",
            "REVISION": REV,
            "ENVIRONMENT": r["dockerfile"],
            "ENVIRONMENT_FILES": json.dumps({
                "hf_repo": REPO,
                "revision": REV,
                "zip_file": "FACET-Terminal-Tasks.zip",
                "archive_path": r["archive_path"],
                "environment_files": r.get("environment_files"),
            }, ensure_ascii=False),
            "WORKDIR": "/task_file",
        })

    _, shards_root = fsspec.core.url_to_fs(SHARDS_S3)
    shards_root = shards_root.rstrip("/")
    tbl_out = pa.Table.from_pylist(shard_rows, schema=SCHEMA)
    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "facet_terminal_facet_terminal_facet_terminal_tasks_6k.parquet"
        pq.write_table(tbl_out, lp, compression="zstd", row_group_size=2000)
        fs.put_file(str(lp), f"{shards_root}/facet_terminal_facet_terminal_facet_terminal_tasks_6k.parquet")
    meta = {
        "slug": "facet_terminal_facet_terminal_facet_terminal_tasks_6k",
        "source": f"FACET-Terminal:{REPO}",
        "revision": REV,
        "total_upstream": total_upstream,
        "kept": len(shard_rows),
        "license": "apache-2.0",
    }
    with fs.open(f"{shards_root}/facet_terminal_facet_terminal_facet_terminal_tasks_6k.meta.json", "wb") as f:
        f.write(json.dumps(meta, indent=2).encode("utf-8"))
    log.info("=== FACET_SHARD_SAVED kept=%d/%d ===", len(shard_rows), total_upstream)


if __name__ == "__main__":
    main()
