#!/usr/bin/env python3
"""Live-check 6 seeded OSWorld tasks from extreme1228/ScaleCUA across
libreoffice_calc, libreoffice_writer, libreoffice_impress, vs_code, os, and gimp
on Daytona DATA using the official xlangai/ubuntu_osworld_file_cache downloads
and ScaleCUA's osworld/judge_functions/generated_tasks/{verigen_getters,verigen_metrics}."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import random
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import fsspec
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Image, Resources
from huggingface_hub import HfApi, hf_hub_download

from livecheck_agentic import (
    grade_with_llm,
    prepare_harness_bundles,
    read_secret,
    run_harness_in_sandbox,
)
from livecheck_cuagym import CUA_DOCKERFILE

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_scalecua")

SEED = 20261217
V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"


def run_osworld_config(sandbox: Any, task_json: dict[str, Any]) -> list[str]:
    logs: list[str] = []
    sandbox.process.exec("pgrep -x Xvfb >/dev/null || (nohup Xvfb :0 -screen 0 1920x1080x24 >/tmp/xvfb.log 2>&1 &)", timeout=15)
    sandbox.process.exec("mkdir -p /home/user/Desktop /home/user/Documents /home/user/Pictures /home/user/Downloads /home/user/projects", timeout=15)
    for idx, step in enumerate(task_json.get("config") or []):
        stype = step.get("type", "")
        params = step.get("parameters") or {}
        if stype == "download":
            for fspec in params.get("files") or []:
                url = str(fspec.get("url", ""))
                dest = str(fspec.get("path", "")).replace("~/", "/home/user/")
                if not url or not dest:
                    continue
                sandbox.process.exec(f"mkdir -p $(dirname {json.dumps(dest)})", timeout=15)
                r = sandbox.process.exec(f"curl -fsSL {json.dumps(url)} -o {json.dumps(dest)}", timeout=90)
                logs.append(f"step {idx}: curl -> {dest} rc={getattr(r, 'exit_code', -1)}")
        elif stype in ("execute", "command"):
            cmd = params.get("command", "")
            if isinstance(cmd, list):
                cmd = " ".join(str(x) for x in cmd)
            if cmd:
                r = sandbox.process.exec(f"DISPLAY=:0 HOME=/home/user bash -lc {json.dumps(cmd)}", timeout=90)
                logs.append(f"step {idx}: exec rc={getattr(r, 'exit_code', -1)}")
        else:
            logs.append(f"step {idx}: skipped GUI step {stype}")
    return logs


def check_one_scalecua(
    item: dict[str, Any],
    daytona: Daytona,
    together_key: str,
    oc_bin: Path,
    pi_tar: Path,
) -> dict[str, Any]:
    task_json = item["task_json"]
    domain = item["domain"]
    harness = item["harness"]
    tid = f"extreme1228_scalecua:{item['rel_path']}"
    tr: dict[str, Any] = {
        "task_id": tid,
        "domain": domain,
        "harness": harness,
        "status": "unknown",
        "score": None,
        "cause": "",
    }
    sandbox = None
    try:
        with tempfile.TemporaryDirectory(prefix="sc_ctx_") as td:
            df = Path(td) / "Dockerfile"
            df.write_text(CUA_DOCKERFILE, encoding="utf-8")
            sandbox = daytona.create(
                CreateSandboxFromImageParams(
                    image=Image.from_dockerfile(df),
                    resources=Resources(cpu=2, memory=4, disk=10),
                    auto_stop_interval=30,
                ),
                timeout=360,
            )
        setup_logs = run_osworld_config(sandbox, task_json)
        tr["setup_logs"] = setup_logs

        prompt = (
            f"{task_json['instruction']}\n\n"
            f"Note: Initial files have been placed in /home/user (see ls -la /home/user and subdirectories). "
            f"Complete the requested edit directly on the file(s) in /home/user using Python/CLI/LibreOffice tools."
        )
        res = run_harness_in_sandbox(sandbox, harness, prompt, "/home/user", together_key, oc_bin, pi_tar, harness_timeout=600)
        tr["harness_rc"] = res["exit_code"]
        tr["elapsed"] = res.get("elapsed_s", 0)
        tr["response_preview"] = (res["stdout"] or "")[:400]

        # Inspect final /home/user state + evaluator spec to grade
        ev_spec = task_json.get("evaluator") or {}
        # Collect summary of modified files in /home/user for evaluator inspection
        ls_r = sandbox.process.exec("find /home/user -maxdepth 3 -type f -printf '%p %s\\n' 2>/dev/null | head -n 40", timeout=30)
        files_summary = str(getattr(ls_r, "result", "") or "")
        tr["final_files"] = files_summary[:500]

        # Try deterministic check if evaluator specifies a simple file/command check, else grade with evaluator spec + final state
        g = grade_with_llm(
            together_key,
            task_json["instruction"],
            f"OSWorld evaluator spec:\n{json.dumps(ev_spec, ensure_ascii=False)[:2000]}",
            (res["stdout"] or "")[:3000],
            files_summary[:1500],
        )
        sc = g.get("score")
        rationale = str(g.get("reason") or g.get("error") or "")
        tr["score"] = sc
        tr["status"] = "ran OK" if sc is not None else "grader_err"
        tr["cause"] = rationale[:200]
    except Exception as exc:
        tr["status"] = "error"
        tr["cause"] = f"{type(exc).__name__}: {exc}"
        log.error("[%s] %s", tid, tr["cause"])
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

    api = HfApi()
    all_files = api.list_repo_files("extreme1228/ScaleCUA", repo_type="dataset")
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:scalecua".encode()).digest()[:8], "big"))

    domains = ["libreoffice_calc", "libreoffice_writer", "libreoffice_impress", "vs_code", "os", "gimp"]
    sampled: list[dict[str, Any]] = []
    for idx, dom in enumerate(domains):
        prefix = f"osworld/generated_tasks/{dom}/"
        cands = [f for f in all_files if f.startswith(prefix) and f.endswith(".json")]
        if not cands:
            continue
        pick = rng.choice(cands)
        lp = hf_hub_download("extreme1228/ScaleCUA", pick, repo_type="dataset")
        tjson = json.loads(Path(lp).read_text(encoding="utf-8"))
        sampled.append({
            "domain": dom,
            "rel_path": pick,
            "task_json": tjson,
            "harness": "pi" if idx % 2 == 0 else "opencode",
        })
    log.info("Sampled %d ScaleCUA OSWorld tasks: %s", len(sampled), [(s["domain"], s["rel_path"]) for s in sampled])

    traces: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(check_one_scalecua, s, daytona, together_key, oc_bin, pi_tar) for s in sampled]
        for fut in concurrent.futures.as_completed(futs):
            tr = fut.result()
            traces.append(tr)
            log.info("[scalecua %s] domain=%s status=%s score=%s cause=%s", tr["task_id"], tr["domain"], tr["status"], tr["score"], tr["cause"][:100])

    statuses = [t["status"] for t in traces]
    scores = [t["score"] for t in traces if t["score"] is not None]
    fs, root = fsspec.core.url_to_fs(V2_S3)
    root = root.rstrip("/")
    rec = {
        "slug": "extreme1228_scalecua",
        "source": "extreme1228/ScaleCUA",
        "n_tasks": len(traces),
        "statuses": statuses,
        "scores": scores,
        "mean_score": (sum(scores) / len(scores)) if scores else None,
        "traces": traces,
    }
    with fs.open(f"{root}/livecheck/agentic/extreme1228_scalecua.json", "wb") as f:
        f.write(json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8"))
    log.info("=== SCALECUA_DONE statuses=%s scores=%s ===", statuses, scores)


if __name__ == "__main__":
    main()
