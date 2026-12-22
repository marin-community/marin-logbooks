#!/usr/bin/env python3
"""Live-check 6 seeded tasks from WebUniverse-NSL/WebUniverse-Env@73fb5c769e43
on Daytona DATA using declarative Dockerfile builds + pi/opencode + GLM-5.3-Flash."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import tarfile
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import fsspec
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Image, Resources
from huggingface_hub import hf_hub_download

from livecheck_agentic import (
    grade_with_llm,
    prepare_harness_bundles,
    read_secret,
    run_harness_in_sandbox,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_webuniverse")

REPO = "WebUniverse-NSL/WebUniverse-Env"
REV = "73fb5c769e43"
SEED = 20261217
V2_S3 = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2"

FALLBACK_BASE = "node:22-bookworm"


def rewrite_dockerfile_if_needed(df_text: str, use_fallback: bool) -> str:
    if not use_fallback:
        return df_text
    # Replace private ghcr.io/webuniverse-nsl/webuniverse-* with public node:22-bookworm + python3 + git
    lines = []
    for ln in df_text.splitlines():
        if re.match(r"^\s*FROM\s+", ln, re.I) and "ghcr.io/webuniverse-nsl/" in ln:
            lines.append(f"FROM {FALLBACK_BASE}")
            lines.append("RUN apt-get update && apt-get install -y --no-install-recommends git python3 python3-pip curl ca-certificates && rm -rf /var/lib/apt/lists/*")
        else:
            lines.append(ln)
    return "\n".join(lines) + "\n"


def check_one_wu(
    item: dict[str, Any],
    daytona: Daytona,
    together_key: str,
    hf_token: str,
    oc_bin: Path,
    pi_tar: Path,
) -> dict[str, Any]:
    tid = item["id"]
    arch = item["archive"]
    harness = item["harness"]
    tr: dict[str, Any] = {
        "task_id": f"webuniverse_nsl_webuniverse_env:{tid}",
        "task_family": item.get("task_family"),
        "verifier": item.get("verifier"),
        "harness": harness,
        "status": "unknown",
        "score": None,
        "cause": "",
        "used_fallback_base": False,
    }
    sandbox = None
    try:
        ap = hf_hub_download(REPO, arch, repo_type="dataset", revision=REV, token=hf_token)
        with tempfile.TemporaryDirectory(prefix=f"wu_{tid}_") as td:
            td_path = Path(td)
            with tarfile.open(ap, "r:*") as tf:
                tf.extractall(td_path)
            task_root = td_path / item["path"]
            env_dir = task_root / "environment"
            df_path = env_dir / "Dockerfile"
            orig_df = df_path.read_text(encoding="utf-8")
            instr_p = task_root / "instruction.md"
            instruction = instr_p.read_text(encoding="utf-8", errors="replace") if instr_p.is_file() else f"Complete the web development task in /workspace ({tid})."

            # Inspect tests/ if present
            tests_dir = task_root / "tests"
            test_files = sorted(str(p.relative_to(task_root)) for p in tests_dir.rglob("*") if p.is_file()) if tests_dir.is_dir() else []
            tr["test_files"] = test_files[:20]

            # Try original Dockerfile first; if GHCR base is private/unpullable, use declarative node:22-bookworm fallback
            try:
                sandbox = daytona.create(
                    CreateSandboxFromImageParams(
                        image=Image.from_dockerfile(df_path),
                        resources=Resources(cpu=2, memory=4, disk=10),
                        auto_stop_interval=30,
                    ),
                    timeout=360,
                )
            except Exception as build_exc:
                log.warning("[%s] original Dockerfile build failed (%s); retrying with public node:22-bookworm base", tid, build_exc)
                tr["orig_build_err"] = str(build_exc)[:250]
                tr["used_fallback_base"] = True
                # Flatten COPY dirs into flat build context or keep env_dir with rewritten Dockerfile
                df_path.write_text(rewrite_dockerfile_if_needed(orig_df, True), encoding="utf-8")
                sandbox = daytona.create(
                    CreateSandboxFromImageParams(
                        image=Image.from_dockerfile(df_path),
                        resources=Resources(cpu=2, memory=4, disk=10),
                        auto_stop_interval=30,
                    ),
                    timeout=360,
                )

            res = run_harness_in_sandbox(sandbox, harness, instruction, "/workspace", together_key, oc_bin, pi_tar, harness_timeout=600)
            tr["harness_rc"] = res["exit_code"]
            tr["elapsed"] = res.get("elapsed_s", 0)
            tr["response_preview"] = (res["stdout"] or "")[:400]

            # Check git diff / modified files in /workspace
            diff_r = sandbox.process.exec("cd /workspace && git status --short && git diff --stat | head -n 40", timeout=30)
            git_summary = str(getattr(diff_r, "result", "") or "")
            tr["git_summary"] = git_summary[:500]

            # Check if a deterministic test.sh exists and can run, else grade with verifier rubric + git diff
            test_sh = tests_dir / "test.sh" if tests_dir.is_dir() else None
            grader_context = ""
            if test_sh and test_sh.is_file():
                grader_context = test_sh.read_text(encoding="utf-8", errors="replace")[:3000]
            else:
                for tfp in (tests_dir.rglob("*") if tests_dir.is_dir() else []):
                    if tfp.is_file() and tfp.suffix in (".py", ".sh", ".md", ".json", ".toml"):
                        grader_context += f"\n--- {tfp.name} ---\n" + tfp.read_text(encoding="utf-8", errors="replace")[:1500]
                        if len(grader_context) > 3500:
                            break

            g = grade_with_llm(
                together_key,
                instruction[:3000],
                f"Verifier spec ({item.get('verifier')}):\n{grader_context[:2500]}",
                (res["stdout"] or "")[:2500],
                git_summary[:1500],
            )
            sc = g.get("score")
            rationale = str(g.get("reason") or g.get("error") or "")
            tr["score"] = sc
            tr["status"] = "ran OK" if sc is not None else "grader_err"
            tr["cause"] = rationale[:200]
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
    hf_token = read_secret("HF_TOKEN")
    daytona = Daytona(DaytonaConfig(api_key=daytona_key))
    oc_bin, pi_tar = prepare_harness_bundles(Path("/tmp/seedtasks_harnesses"))

    idx_p = hf_hub_download(REPO, "index.jsonl", repo_type="dataset", revision=REV, token=hf_token)
    rows = [json.loads(ln) for ln in Path(idx_p).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:webuniverse".encode()).digest()[:8], "big"))

    text_rows = [r for r in rows if r.get("task_family") == "text-grounded"]
    vis_rows = [r for r in rows if r.get("task_family") == "vision-grounded"]
    sampled = rng.sample(text_rows, 3) + rng.sample(vis_rows, 3)
    for i, s in enumerate(sampled):
        s["harness"] = "pi" if i % 2 == 0 else "opencode"
        # Ensure archive path
        if "archive" not in s:
            num = int(s["id"].split("-")[-1])
            s["archive"] = f"archives/{num // 1000:03d}/{s['id']}.tar.gz"
    log.info("Sampled 6 WebUniverse-Env tasks: %s", [(s["id"], s["task_family"], s["archive"]) for s in sampled])

    traces = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(check_one_wu, s, daytona, together_key, hf_token, oc_bin, pi_tar) for s in sampled]):
            tr = fut.result()
            traces.append(tr)
            log.info("[wu %s] fam=%s fb=%s status=%s score=%s cause=%s", tr["task_id"], tr["task_family"], tr["used_fallback_base"], tr["status"], tr["score"], tr["cause"][:100])

    statuses = [t["status"] for t in traces]
    scores = [t["score"] for t in traces if t["score"] is not None]
    fs, root = fsspec.core.url_to_fs(V2_S3)
    root = root.rstrip("/")
    rec = {
        "slug": "webuniverse_nsl_webuniverse_env",
        "source": REPO,
        "revision": REV,
        "n_tasks": len(traces),
        "statuses": statuses,
        "scores": scores,
        "mean_score": (sum(scores) / len(scores)) if scores else None,
        "traces": traces,
    }
    with fs.open(f"{root}/livecheck/agentic/webuniverse_nsl_webuniverse_env.json", "wb") as f:
        f.write(json.dumps(rec, indent=2, ensure_ascii=False).encode("utf-8"))
    log.info("=== WEBUNIVERSE_DONE statuses=%s scores=%s ===", statuses, scores)


if __name__ == "__main__":
    main()
