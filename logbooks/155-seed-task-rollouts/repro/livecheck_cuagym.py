#!/usr/bin/env python3
"""Live-check 6 CUA-Gym tasks across libreoffice_calc, libreoffice_writer,
libreoffice_impress, vscode, multi_apps, and 1 mock_web app on Daytona DATA.
Follows the xlangai/CUA-Gym README:
1. Extract artifacts/cua_gym_tasks_v1.tar.zst (skipping macOS ._ AppleDouble entries).
2. Materialize web URL placeholders via scripts/materialize_dataset_urls.py
   (--use-hosted-defaults ONLY for this live check; recorded explicitly in trace).
3. Build declarative Daytona DATA image with LibreOffice, VS Code, PDF tools, GIMP, Xvfb.
4. Run config setup -> pi/opencode with GLM-5.3-Flash -> reward.py.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import fsspec
import pyarrow.parquet as pq
import zstandard as zstd
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Image, Resources
from huggingface_hub import hf_hub_download

from livecheck_agentic import (
    prepare_harness_bundles,
    read_secret,
    run_harness_in_sandbox,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_cuagym")

SEED = 20261217
V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"

CUA_DOCKERFILE = """FROM python:3.12-slim
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \\
    bash ca-certificates curl git wget gnupg xvfb x11-utils xdotool \\
    libreoffice-core libreoffice-writer libreoffice-calc libreoffice-impress \\
    poppler-utils gimp imagemagick sqlite3 jq libxml2-utils \\
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \\
    openpyxl python-docx python-pptx lxml pypdf pdfplumber reportlab \\
    pillow numpy scipy pandas requests beautifulsoup4 pyyaml odfpy
RUN useradd -m -s /bin/bash user && mkdir -p /home/user/Desktop /home/user/Documents /home/user/Pictures /home/user/Downloads /home/user/projects \\
    && chown -R user:user /home/user
WORKDIR /home/user
"""


def run_config_steps(sandbox: Any, task_dir: Path, task_json: dict[str, Any]) -> list[str]:
    """Execute CUA-Gym task.json config steps inside the Daytona sandbox."""
    logs: list[str] = []
    # Ensure Xvfb :0 is running so launch_gui() never hangs or fails
    sandbox.process.exec("pgrep -x Xvfb >/dev/null || (nohup Xvfb :0 -screen 0 1920x1080x24 >/tmp/xvfb.log 2>&1 &)", timeout=15)
    sandbox.process.exec("mkdir -p /home/user/Desktop /home/user/Documents /home/user/Pictures /home/user/Downloads /home/user/projects /home/user/task_bundle", timeout=15)

    # Upload all task bundle files (except reward.py so agent can't cheat)
    for fp in sorted(task_dir.rglob("*")):
        if not fp.is_file() or fp.name == "reward.py" or fp.name.startswith("._"):
            continue
        rel = fp.relative_to(task_dir).as_posix()
        sandbox.fs.upload_file(fp.read_bytes(), f"/home/user/task_bundle/{rel}")

    for idx, step in enumerate(task_json.get("config") or []):
        stype = step.get("type", "")
        params = step.get("parameters") or {}
        if stype == "download":
            for fspec in params.get("files") or []:
                url = str(fspec.get("url", ""))
                dest = str(fspec.get("path", ""))
                if not dest:
                    continue
                dest = dest.replace("~/", "/home/user/")
                sandbox.process.exec(f"mkdir -p $(dirname {json.dumps(dest)})", timeout=15)
                if url.startswith("./") or url.startswith("../") or (not url.startswith("http")):
                    rel = url.lstrip("./")
                    local_f = task_dir / rel
                    if local_f.is_file():
                        sandbox.fs.upload_file(local_f.read_bytes(), dest)
                        logs.append(f"step {idx}: copied bundle {rel} -> {dest}")
                    else:
                        logs.append(f"step {idx}: missing local {rel}")
                else:
                    r = sandbox.process.exec(f"curl -fsSL {json.dumps(url)} -o {json.dumps(dest)}", timeout=60)
                    logs.append(f"step {idx}: curl {url} -> {dest} rc={getattr(r, 'exit_code', -1)}")
        elif stype == "execute":
            cmd = params.get("command", "")
            if isinstance(cmd, list):
                cmd = " ".join(str(x) for x in cmd)
            if cmd:
                r = sandbox.process.exec(f"DISPLAY=:0 HOME=/home/user bash -lc {json.dumps(cmd)}", timeout=120)
                out = str(getattr(r, "result", "") or "")[:300]
                logs.append(f"step {idx}: exec rc={getattr(r, 'exit_code', -1)} out={out!r}")
        elif stype == "command":
            cmd = params.get("command", "")
            if isinstance(cmd, list):
                cmd = " ".join(str(x) for x in cmd)
            if cmd:
                r = sandbox.process.exec(f"DISPLAY=:0 HOME=/home/user bash -lc {json.dumps(cmd)}", timeout=120)
                logs.append(f"step {idx}: cmd rc={getattr(r, 'exit_code', -1)}")
        elif stype == "sleep":
            time.sleep(min(float(params.get("seconds", 1)), 3.0))
        else:
            logs.append(f"step {idx}: skipped GUI-only step type={stype}")
    return logs


def run_reward_py(sandbox: Any, reward_bytes: bytes) -> dict[str, Any]:
    """Upload reward.py after the agent finishes and execute it to get the deterministic score."""
    sandbox.fs.upload_file(reward_bytes, "/tmp/cua_reward.py")
    runner = """
import importlib.util, inspect, io, os, re, sys, traceback
from contextlib import redirect_stdout

spec = importlib.util.spec_from_file_location("cua_reward", "/tmp/cua_reward.py")
mod = importlib.util.module_from_spec(spec)
buf = io.StringIO()
score = None
err = None
try:
    with redirect_stdout(buf):
        spec.loader.exec_module(mod)
    # Try standard CUA-Gym entrypoints: main(), evaluate(), verify_task(...)
    for fname in ("evaluate", "score", "main", "verify"):
        fn = getattr(mod, fname, None)
        if callable(fn):
            sig = inspect.signature(fn)
            if len(sig.parameters) == 0:
                with redirect_stdout(buf):
                    res = fn()
                if isinstance(res, (int, float)):
                    score = float(res)
                break
    if score is None:
        # Also run as __main__ script to capture printed score
        import subprocess
        p = subprocess.run([sys.executable, "/tmp/cua_reward.py"], capture_output=True, text=True, timeout=60, env={**os.environ, "HOME": "/home/user", "DISPLAY": ":0"})
        out_all = buf.getvalue() + "\\n" + p.stdout + "\\n" + p.stderr
        # Parse final float on last lines or Score: X.XX
        for pat in [r"(?:final|total)?\\s*score\\s*[:=]\\s*([0-9]+(?:\\.[0-9]+)?)", r"reward\\s*[:=]\\s*([0-9]+(?:\\.[0-9]+)?)", r"^([01](?:\\.[0-9]+)?)\\s*$"]:
            ms = re.findall(pat, out_all, flags=re.I | re.M)
            if ms:
                score = float(ms[-1])
                break
        print("SCORE_JSON:" + __import__("json").dumps({"score": score, "rc": p.returncode, "out": out_all[-800:]}))
    else:
        print("SCORE_JSON:" + __import__("json").dumps({"score": score, "rc": 0, "out": buf.getvalue()[-800:]}))
except Exception as exc:
    print("SCORE_JSON:" + __import__("json").dumps({"score": None, "error": repr(exc), "tb": traceback.format_exc()[-500:], "out": buf.getvalue()[-400:]}))
"""
    sandbox.fs.upload_file(runner.encode("utf-8"), "/tmp/run_cua_reward.py")
    r = sandbox.process.exec("HOME=/home/user DISPLAY=:0 python3 /tmp/run_cua_reward.py", timeout=90)
    out = str(getattr(r, "result", "") or "")
    for ln in reversed(out.splitlines()):
        if ln.startswith("SCORE_JSON:"):
            return json.loads(ln[len("SCORE_JSON:") :])
    return {"score": None, "error": f"No SCORE_JSON in output: {out[-400:]}"}


def check_one_cua(
    item: dict[str, Any],
    daytona: Daytona,
    together_key: str,
    oc_bin: Path,
    pi_tar: Path,
    extract_root: Path,
) -> dict[str, Any]:
    tid = item["id"]
    cat = item["category"]
    harness = item["harness"]
    task_dir = extract_root / tid
    task_json = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    reward_bytes = (task_dir / "reward.py").read_bytes()

    tr: dict[str, Any] = {
        "task_id": f"xlangai_cua_gym:{tid}",
        "category": cat,
        "app_family": item["app_family"],
        "app_type": item["app_type"],
        "harness": harness,
        "hosted_defaults_used": item["app_family"] == "mock_web",
        "status": "unknown",
        "score": None,
        "cause": "",
    }
    sandbox = None
    try:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="cua_ctx_") as td:
            df = Path(td) / "Dockerfile"
            df.write_text(CUA_DOCKERFILE, encoding="utf-8")
            img = Image.from_dockerfile(df)
            sandbox = daytona.create(
                CreateSandboxFromImageParams(
                    image=img,
                    resources=Resources(cpu=2, memory=4, disk=10),
                    auto_stop_interval=30,
                ),
                timeout=360,
            )
        log.info("[%s] sandbox ready in %.1fs (%s)", tid, time.time() - t0, cat)

        setup_logs = run_config_steps(sandbox, task_dir, task_json)
        tr["setup_logs"] = setup_logs

        prompt = (
            f"{task_json['instruction']}\n\n"
            f"Note: The task workspace is /home/user (with files created by initial setup in /home/user, "
            f"/home/user/projects, /home/user/Pictures, /home/user/Documents, or /home/user/Desktop). "
            f"You may edit files directly using Python/CLI/LibreOffice tools in /home/user."
        )
        res = run_harness_in_sandbox(
            sandbox,
            harness,
            prompt,
            "/home/user",
            together_key,
            oc_bin,
            pi_tar,
            harness_timeout=600,
        )
        tr["harness_rc"] = res["exit_code"]
        tr["elapsed"] = res.get("elapsed_s", 0)
        tr["response_preview"] = (res["stdout"] or "")[:400]

        ev = run_reward_py(sandbox, reward_bytes)
        tr["eval"] = ev
        if ev.get("score") is not None:
            tr["score"] = float(ev["score"])
            tr["status"] = "ran OK"
            tr["cause"] = f"reward.py score={tr['score']}"
        else:
            tr["status"] = "grader_err"
            tr["cause"] = str(ev.get("error") or ev.get("out"))[:250]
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
    daytona = Daytona(DaytonaConfig(api_key=daytona_key))
    oc_bin, pi_tar = prepare_harness_bundles(Path("/tmp/seedtasks_harnesses"))

    # Download metadata parquet, materialize script, url_variables.json, and tar.zst
    pq_p = hf_hub_download("xlangai/CUA-Gym", "data/tasks.parquet", repo_type="dataset")
    mat_py = hf_hub_download("xlangai/CUA-Gym", "scripts/materialize_dataset_urls.py", repo_type="dataset")
    url_vars = hf_hub_download("xlangai/CUA-Gym", "url_variables.json", repo_type="dataset")
    tar_zst = hf_hub_download("xlangai/CUA-Gym", "artifacts/cua_gym_tasks_v1.tar.zst", repo_type="dataset")

    tbl = pq.read_table(pq_p)
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:cuagym".encode()).digest()[:8], "big"))

    buckets: dict[str, list[dict[str, Any]]] = {
        "libreoffice_calc": [],
        "libreoffice_writer": [],
        "libreoffice_impress": [],
        "vscode": [],
        "multi_apps": [],
        "mock_web": [],
    }
    for i in range(tbl.num_rows):
        at = tbl["app_type"][i].as_py()
        af = tbl["app_family"][i].as_py()
        rec = {"id": tbl["id"][i].as_py(), "app_type": at, "app_family": af}
        if at in buckets:
            buckets[at].append(rec)
        elif af == "mock_web":
            buckets["mock_web"].append(rec)

    sampled: list[dict[str, Any]] = []
    for idx, cat in enumerate(["libreoffice_calc", "libreoffice_writer", "libreoffice_impress", "vscode", "multi_apps", "mock_web"]):
        pick = rng.choice(buckets[cat])
        pick["category"] = cat
        pick["harness"] = "pi" if idx % 2 == 0 else "opencode"
        sampled.append(pick)
    wanted = {s["id"] for s in sampled}
    log.info("Sampled 6 CUA-Gym tasks: %s", [(s["category"], s["app_type"], s["id"]) for s in sampled])

    # Extract only the 6 sampled task bundles (skipping ._* AppleDouble files)
    extract_root = Path("/tmp/cua_gym_extracted")
    extract_root.mkdir(parents=True, exist_ok=True)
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
                    if parts[0] in wanted:
                        dst = extract_root / "/".join(parts)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        fobj = tf.extractfile(m)
                        if fobj:
                            dst.write_bytes(fobj.read())

    # Materialize URL placeholders using --use-hosted-defaults ONLY for live check
    mat_out = Path("/tmp/cua_gym_materialized")
    proc = subprocess.run(
        [
            sys.executable,
            mat_py,
            "--input",
            str(extract_root),
            "--output",
            str(mat_out),
            "--manifest",
            url_vars,
            "--use-hosted-defaults",
        ],
        capture_output=True,
        text=True,
    )
    log.info("materialize_dataset_urls.py rc=%d out=%s err=%s", proc.returncode, proc.stdout[:300], proc.stderr[:300])
    work_root = mat_out if proc.returncode == 0 and mat_out.exists() else extract_root

    traces: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(check_one_cua, s, daytona, together_key, oc_bin, pi_tar, work_root) for s in sampled]
        for fut in concurrent.futures.as_completed(futs):
            tr = fut.result()
            traces.append(tr)
            log.info("[%s] cat=%s harness=%s status=%s score=%s cause=%s", tr["task_id"], tr["category"], tr["harness"], tr["status"], tr["score"], tr["cause"][:120])

    statuses = [t["status"] for t in traces]
    scores = [t["score"] for t in traces if t["score"] is not None]
    fs, root = fsspec.core.url_to_fs(V2_S3)
    root = root.rstrip("/")
    rec = {
        "slug": "xlangai_cua_gym",
        "source": "xlangai/CUA-Gym",
        "hosted_defaults_note": "Used scripts/materialize_dataset_urls.py --use-hosted-defaults ONLY for the 1 mock_web live-check task.",
        "n_tasks": len(traces),
        "statuses": statuses,
        "scores": scores,
        "mean_score": (sum(scores) / len(scores)) if scores else None,
        "traces": traces,
    }
    with fs.open(f"{root}/livecheck/agentic/xlangai_cua_gym.json", "wb") as f:
        f.write(json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8"))
    log.info("=== CUAGYM_DONE statuses=%s scores=%s ===", statuses, scores)


if __name__ == "__main__":
    main()
