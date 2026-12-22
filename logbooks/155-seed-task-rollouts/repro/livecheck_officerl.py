#!/usr/bin/env python3
"""Live-check 6 seeded tasks (2 PPT, 2 Excel, 2 Word) from baidu-frontier-research/OfficeRL-500
on Daytona DATA using decoded seed_files in /workspace/<target_name> and the official
baidu-frontier-research/OfficeRL deterministic OOXML rule evaluator."""
from __future__ import annotations

import base64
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
import pyarrow.parquet as pq
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Image, Resources
from huggingface_hub import hf_hub_download

from livecheck_agentic import (
    TOGETHER_BASE_URL,
    TOGETHER_MODEL,
    prepare_harness_bundles,
    read_secret,
    run_harness_in_sandbox,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_officerl")

SEED = 20261217
V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"
OFFICERL_REPO = "https://github.com/baidu-frontier-research/OfficeRL.git"

DOCKERFILE = """FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends \\
    bash ca-certificates curl git libreoffice-core libreoffice-writer libreoffice-calc libreoffice-impress \\
    poppler-utils libxml2-utils && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir python-docx openpyxl python-pptx lxml pypdf pandas
WORKDIR /workspace
"""


def clone_officerl(dest: Path) -> str:
    if not dest.exists():
        subprocess.run(["git", "clone", "--depth", "1", OFFICERL_REPO, str(dest)], check=True)
    sha = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    log.info("Cloned OfficeRL repo @ %s", sha)
    # Inspect top-level and rule evaluator files
    py_files = sorted(str(p.relative_to(dest)) for p in dest.rglob("*.py"))
    log.info("OfficeRL python files (%d): %s", len(py_files), py_files[:40])
    return sha


def evaluate_officerl_file(officerl_dir: Path, work_dir: Path, seed_dir: Path, rules_json_str: str) -> dict[str, Any]:
    """Run baidu-frontier-research/OfficeRL official officerl_rules.engine.score_app."""
    rules_path = work_dir / "officerl_rules_task.json"
    rules_path.write_text(rules_json_str, encoding="utf-8")
    helper = f"""
import json, sys
from pathlib import Path

repo = Path({str(officerl_dir)!r})
sys.path.insert(0, str(repo))
from officerl_rules.engine import score_app
from officerl_rules.ooxml import OpenXmlPackage

class SimpleRuleContext:
    def __init__(self, result_path: Path, seed_dir: Path, seed_file: Path | None):
        self.result_path = result_path
        self._seed_dir = seed_dir
        self._seed_file = seed_file
        self._seed_pkg = None

    def find_question_file(self, name: str) -> Path | None:
        p = self._seed_dir / name
        if p.exists():
            return p
        p2 = self.result_path.parent / name
        return p2 if p2.exists() else None

    def seed_document(self):
        if self._seed_file and self._seed_file.exists():
            if self._seed_pkg is None:
                self._seed_pkg = OpenXmlPackage(self._seed_file)
            return self._seed_pkg
        return None

rules_obj = json.loads(Path({str(rules_path)!r}).read_text(encoding="utf-8"))
work_dir = Path({str(work_dir)!r})
seed_dir = Path({str(seed_dir)!r})
rules_by_app = rules_obj.get("rules") or {{}}
targets = rules_obj.get("target_files") or {{}}

total_earned = 0.0
total_possible = 0.0
details = []
for app, definition in rules_by_app.items():
    tinfo = targets.get(app) or {{}}
    tname = tinfo.get("name") if isinstance(tinfo, dict) else str(tinfo)
    student_file = work_dir / tname
    seed_file = seed_dir / tname
    if not student_file.exists():
        cands = [p for p in work_dir.iterdir() if p.is_file() and p.name != "officerl_rules_task.json"]
        if cands:
            student_file = cands[0]
    ctx = SimpleRuleContext(student_file, seed_dir, seed_file if seed_file.exists() else None)
    lines = score_app(app, definition, student_file, ctx)
    for ln in lines:
        earned = float(getattr(ln, "score", getattr(ln, "earned_score", 0.0)))
        possible = float(getattr(ln, "full_score", getattr(ln, "max_score", 1.0)))
        total_earned += earned
        total_possible += possible
        details.append({{"app": app, "earned": earned, "possible": possible, "repr": repr(ln)[:250]}})

final_score = (total_earned / total_possible) if total_possible > 0 else 0.0
print("OFFICERL_SCORE:" + json.dumps({{"score": round(final_score, 4), "earned": total_earned, "possible": total_possible, "details": details}}))
"""
    proc = subprocess.run([sys.executable, "-c", helper], capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return {"ok": False, "score": None, "error": f"rc={proc.returncode} stderr={proc.stderr[-600:]}"}
    for ln in reversed(proc.stdout.splitlines()):
        if ln.startswith("OFFICERL_SCORE:"):
            out = json.loads(ln[len("OFFICERL_SCORE:") :])
            return {"ok": True, "score": float(out["score"]), "raw": out}
    return {"ok": False, "score": None, "error": f"No OFFICERL_SCORE in stdout={proc.stdout[-400:]}"}


def check_one_task(
    task: dict[str, Any],
    daytona: Daytona,
    together_key: str,
    oc_bin: Path,
    pi_tar: Path,
    officerl_dir: Path,
) -> dict[str, Any]:
    tid = task["task_id"]
    app = task["app"]
    harness = task["harness"]
    target_name = task["target_name"]
    seed_files = task["seed_files"]
    rules_json = task["officerl_rules_task_json"]
    prompt = task["prompt"]

    tr: dict[str, Any] = {
        "task_id": tid,
        "app": app,
        "target_name": target_name,
        "harness": harness,
        "status": "unknown",
        "score": None,
        "cause": "",
    }
    sandbox = None
    try:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix="officerl_ctx_") as td:
            df = Path(td) / "Dockerfile"
            df.write_text(DOCKERFILE, encoding="utf-8")
            img = Image.from_dockerfile(df)
            sandbox = daytona.create(
                CreateSandboxFromImageParams(
                    image=img,
                    resources=Resources(cpu=2, memory=4, disk=10),
                    auto_stop_interval=30,
                ),
                timeout=300,
            )
        log.info("[%s] sandbox ready in %.1fs (%s, %s)", tid, time.time() - t0, app, target_name)

        # Decode seed_files into /workspace/<name>
        sandbox.process.exec("mkdir -p /workspace", timeout=30)
        for sf in seed_files:
            fname = sf["name"]
            raw_bytes = base64.b64decode(sf["content_b64"])
            sandbox.fs.upload_file(raw_bytes, f"/workspace/{fname}")
        log.info("[%s] uploaded %d seed_files into /workspace/", tid, len(seed_files))

        res = run_harness_in_sandbox(
            sandbox,
            harness,
            prompt,
            "/workspace",
            together_key,
            oc_bin,
            pi_tar,
            harness_timeout=600,
        )
        tr["harness_rc"] = res["exit_code"]
        tr["elapsed"] = res.get("elapsed_s", 0)
        tr["response_preview"] = (res["stdout"] or "")[:400]

        # Download the edited target file and run official OfficeRL deterministic evaluator
        with tempfile.TemporaryDirectory(prefix="officerl_eval_") as ed:
            ed_path = Path(ed) / "edited"
            sd_path = Path(ed) / "seed"
            ed_path.mkdir(parents=True, exist_ok=True)
            sd_path.mkdir(parents=True, exist_ok=True)
            for sf in seed_files:
                fname = sf["name"]
                (sd_path / fname).write_bytes(base64.b64decode(sf["content_b64"]))
                try:
                    edited = sandbox.fs.download_file(f"/workspace/{fname}")
                    (ed_path / fname).write_bytes(edited)
                except Exception as exc:
                    tr["download_err"] = str(exc)
            ev = evaluate_officerl_file(officerl_dir, ed_path, sd_path, rules_json)
            tr["eval"] = ev
            if ev.get("ok") and ev.get("score") is not None:
                tr["score"] = float(ev["score"])
                tr["status"] = "ran OK"
                tr["cause"] = f"deterministic OOXML score={tr['score']}"
            else:
                tr["status"] = "grader_err"
                tr["cause"] = str(ev.get("error") or ev.get("raw"))[:300]
    except Exception as exc:
        tr["status"] = "error"
        tr["cause"] = f"{type(exc).__name__}: {exc}"
        log.error("[%s] %s\n%s", tid, tr["cause"], traceback.format_exc()[-600:])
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

    officerl_dir = Path("/tmp/OfficeRL")
    officerl_sha = clone_officerl(officerl_dir)

    # Load OfficeRL-500 raw parquet
    pq_path = hf_hub_download("baidu-frontier-research/OfficeRL-500", "officerl_500.parquet", repo_type="dataset")
    tbl = pq.read_table(pq_path)

    by_app: dict[str, list[dict[str, Any]]] = {"PPT": [], "Excel": [], "Word": []}
    for i in range(tbl.num_rows):
        ei = tbl["extra_info"][i].as_py()
        if isinstance(ei, str):
            ei = json.loads(ei)
        tobj = ei.get("tools_kwargs", {}).get("task", {})
        if isinstance(tobj, str):
            tobj = json.loads(tobj)
        meta = tobj.get("metadata", {})
        if isinstance(meta, str):
            meta = json.loads(meta)
        app = meta.get("app", "unknown")
        prompt_msgs = tobj.get("prompt") or tbl["prompt"][i].as_py()
        if isinstance(prompt_msgs, str):
            prompt_msgs = json.loads(prompt_msgs)
        prompt_text = "\n\n".join(m.get("content", "") for m in prompt_msgs if isinstance(m, dict))
        if app in by_app:
            by_app[app].append({
                "task_id": f"baidu_frontier_research_officerl_500:{meta['instance_id']}",
                "app": app,
                "target_name": meta["target_name"],
                "seed_files": meta["seed_files"],
                "officerl_rules_task_json": meta["officerl_rules_task_json"],
                "prompt": prompt_text,
            })

    rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:officerl".encode()).digest()[:8], "big"))
    sampled: list[dict[str, Any]] = []
    for app in ("PPT", "Excel", "Word"):
        picks = rng.sample(by_app[app], 2)
        sampled.extend(picks)
    for idx, t in enumerate(sampled):
        t["harness"] = "pi" if idx % 2 == 0 else "opencode"

    log.info("Running 6 OfficeRL-500 live checks (2 PPT, 2 Excel, 2 Word) ...")
    traces: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(check_one_task, t, daytona, together_key, oc_bin, pi_tar, officerl_dir) for t in sampled]
        for fut in concurrent.futures.as_completed(futs):
            tr = fut.result()
            traces.append(tr)
            log.info("[%s] app=%s harness=%s status=%s score=%s cause=%s", tr["task_id"], tr["app"], tr["harness"], tr["status"], tr["score"], tr["cause"][:120])

    statuses = [t["status"] for t in traces]
    scores = [t["score"] for t in traces if t["score"] is not None]
    fs, root = fsspec.core.url_to_fs(V2_S3)
    root = root.rstrip("/")
    rec = {
        "slug": "baidu_frontier_research_officerl_500",
        "source": "baidu-frontier-research/OfficeRL-500",
        "officerl_repo_sha": officerl_sha,
        "n_tasks": len(traces),
        "statuses": statuses,
        "scores": scores,
        "mean_score": (sum(scores) / len(scores)) if scores else None,
        "traces": traces,
    }
    with fs.open(f"{root}/livecheck/agentic/baidu_frontier_research_officerl_500.json", "wb") as f:
        f.write(json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8"))
    log.info("=== OFFICERL_DONE statuses=%s scores=%s ===", statuses, scores)


if __name__ == "__main__":
    main()
