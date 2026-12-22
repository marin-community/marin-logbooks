#!/usr/bin/env python3
"""Lean 4 kernel grading inside an Iris CPU job.

The coordinator's arbitration is that the disk quota of a Daytona sandbox is not a reason to leave a
Lean source ungraded: this job installs the pinned toolchain and Mathlib from the cache inside the job's
own disk, then compiles each model proof. A proof compiles (exit 0, no `sorry`) -> 1, anything else -> 0.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("leanjob")

MODEL = "zai-org/GLM-5.3-Flash"
TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
SECRET_DIR = Path("/run/rigging/secrets")
MATHLIB_COMMIT = "d13f23b723b8a846827a245b89c10fc7d3f11612"
SHIPPED = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2/seed_tasks.parquet"
LEAN_ROOT = Path("/tmp/lean")
SOURCES = {
    "marcusm117_proofnet_verified": "fuzzed ProofNet statement",
    "goedel_v3": "Goedel Prover V3 training statement",
    "project_numina_kimina_prover_promptset": "Kimina promptset statement",
    "goedellm_rl_dataset_v2_lean4_completion": "GoedelLM lean4 completion",
    "goedellm_rl_dataset_v2_lean4_revision": "GoedelLM lean4 revision",
}


def secret(name: str) -> str:
    path = SECRET_DIR / name
    if path.is_file():
        text = path.read_text().strip()
        return text.split("=", 1)[1].strip() if text.startswith(f"{name}=") else text
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"missing secret {name}")
    return value


def sh(cmd: str, timeout: int = 3600, cwd: Path | None = None, env: dict[str, str] | None = None) -> tuple[int, str]:
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
    return res.returncode, (res.stdout + res.stderr)[-3000:]


def chat(prompt: str, max_tokens: int = 16384) -> str:
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "reasoning_effort": "low",
        }
    ).encode()
    last: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                TOGETHER_URL,
                data=body,
                headers={
                    "Authorization": f"Bearer {secret('TOGETHER_API_KEY')}",
                    "Content-Type": "application/json",
                    "User-Agent": "curl/8.0",
                },
            )
            with urllib.request.urlopen(req, timeout=600) as resp:
                return json.loads(resp.read().decode())["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001 - retried below
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"model call failed: {last}")


def setup_lean() -> tuple[bool, str, dict[str, str]]:
    env = dict(os.environ)
    env["ELAN_HOME"] = str(LEAN_ROOT / "elan")
    env["PATH"] = f"{LEAN_ROOT}/elan/bin:" + env.get("PATH", "")
    LEAN_ROOT.mkdir(parents=True, exist_ok=True)
    steps = [
        ("https://github.com/leanprover/elan/releases/download/v4.2.4/elan-x86_64-unknown-linux-gnu.tar.gz", "/tmp/elan.tgz"),
    ]
    for url, dest in steps:
        code, out = sh(f"curl -fsSL {url} -o {dest}", 600)
        if code != 0:
            return False, f"elan download failed: {out[-300:]}", env
    code, out = sh("tar -xzf /tmp/elan.tgz -C /tmp elan-init && /tmp/elan-init -y --default-toolchain none --no-modify-path", 600, env=env)
    if code != 0:
        return False, f"elan install failed: {out[-400:]}", env
    code, out = sh(f"mkdir -p {LEAN_ROOT}/mathlib && cd {LEAN_ROOT}/mathlib && "
                   f"git init -q && git fetch -q --depth 1 https://github.com/leanprover-community/mathlib4.git {MATHLIB_COMMIT} && "
                   "git checkout -q FETCH_HEAD && cat lean-toolchain", 1800, env=env)
    if code != 0:
        return False, f"mathlib clone failed: {out[-400:]}", env
    toolchain = out.strip().splitlines()[-1]
    code, out = sh(f"elan default '{toolchain}'", 900, env=env)
    if code != 0:
        return False, f"elan default failed: {out[-400:]}", env
    code, out = sh(f"cd {LEAN_ROOT}/mathlib && lake exe cache get", 5400, env=env)
    if code != 0:
        return False, f"mathlib cache failed: {out[-600:]}", env
    code, out = sh(f"cd {LEAN_ROOT}/mathlib && printf 'import Mathlib\\ntheorem ok (n : Nat) : n + 0 = n := by simp\\n' > /tmp/ok.lean && "
                   "lake env lean /tmp/ok.lean", 1800, env=env)
    if code != 0:
        return False, f"sanity compile failed: {out[-600:]}", env
    log.info("lean toolchain ready: %s", toolchain)
    return True, toolchain, env


def signature(task: str) -> str:
    """The frozen theorem: a lean4 block if there is one, else the bare theorem up to `:= by sorry`."""
    for pattern in (r"```lean4?\n(.*?)```",):
        m = re.search(pattern, task, flags=re.S)
        if m:
            block = m.group(1)
            m2 = re.search(r"(theorem\s+.*)", block, flags=re.S)
            if m2:
                return m2.group(1).strip().rstrip("`")
    m = re.search(r"(theorem\s+.*?:=\s*by\s*sorry)", task, flags=re.S)
    return m.group(1).strip().rstrip("`") if m else ""


def proof_body(reply: str) -> str:
    m = re.search(r"```lean4?\n(.*?)```", reply, flags=re.S)
    body = m.group(1) if m else reply
    body = re.sub(r"^\s*import\s+\S+.*$", "", body, flags=re.M)
    m2 = re.search(r"theorem\s+.*?:=\s*by\s*(.*)$", body, flags=re.S)
    if m2:
        body = m2.group(1)
    return body.strip()


def main() -> None:
    import io

    import fsspec
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("--per-source", type=int, default=3)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--shipped", default=SHIPPED)
    parser.add_argument("--out", default="s3://marin-rno2a/marin/users/benfeuer/seedtasks/seedpartner-livecheck/lean/20261217-v1")
    args = parser.parse_args()

    fs, path = fsspec.core.url_to_fs(args.shipped)
    tbl = pq.read_table(io.BytesIO(fs.cat_file(path)), columns=["TASK", "TASK_ID"])
    wanted = set(args.only) if args.only else set(SOURCES)
    by_slug: dict[str, list[dict[str, str]]] = {s: [] for s in SOURCES if s in wanted}
    for task, tid in zip(tbl["TASK"].to_pylist(), tbl["TASK_ID"].to_pylist()):
        slug = (tid or "").split(":", 1)[0]
        base = slug[: -len("_fuzzed")] if slug.endswith("_fuzzed") else slug
        if base in by_slug and len(by_slug[base]) < args.per_source:
            by_slug[base].append({"task": task or "", "task_id": tid or ""})

    ok, toolchain, env = setup_lean()
    results: dict[str, Any] = {"toolchain": toolchain if ok else None, "setup_ok": ok, "sources": {}}
    if not ok:
        results["setup_error"] = toolchain
    else:
        lean_path = sh(f"cd {LEAN_ROOT}/mathlib && lake env printenv LEAN_PATH", 600, env=env)[1].strip().splitlines()[-1]
        env["LEAN_PATH"] = lean_path
        work = LEAN_ROOT / "work"
        work.mkdir(exist_ok=True)
        for slug, rows in by_slug.items():
            traces = []
            for row in rows:
                sig = signature(row["task"])
                trace: dict[str, Any] = {"task_id": row["task_id"]}
                if not sig:
                    trace.update(status="task missing context", cause="no Lean theorem signature in the task text")
                    traces.append(trace)
                    continue
                try:
                    prompt = (
                        "Complete this Lean 4 theorem. Reply with one lean4 code block holding the full theorem with "
                        "your proof in place of `sorry`. No `sorry`, no new axioms.\n\n"
                        f"```lean4\nimport Mathlib\n{sig}\n```"
                    )
                    reply = chat(prompt)
                    for extra in range(3):
                        if reply.strip():
                            break
                        log.info("[%s] empty reply, retry %d", slug, extra + 1)
                        reply = chat(prompt, max_tokens=32768)
                except Exception as exc:  # noqa: BLE001 - reported per task
                    trace.update(status="model_error", cause=f"{type(exc).__name__}: {exc}"[:200])
                    traces.append(trace)
                    continue
                body = proof_body(reply)
                if not body:
                    trace.update(status="model_error", cause="empty reply or no proof body")
                    traces.append(trace)
                    continue
                head = sig.split(":= by")[0].strip()
                (work / "Proof.lean").write_text(f"import Mathlib\n{head} := by\n{body}\n")
                code, out = sh("lake env lean Proof.lean", 1800, cwd=work, env=env)
                failed = code != 0 or "sorry" in out.lower() or "error" in out.lower()
                trace.update(
                    status="graded",
                    score=0.0 if failed else 1.0,
                    lean_exit=code,
                    cause=("compiled without sorry" if not failed else out.replace("\n", " ")[-600:]),
                )
                traces.append(trace)
                log.info("[%s] %s lean=%s score=%s", slug, trace["task_id"][-22:], code, trace["score"])
            graded = [t for t in traces if t.get("score") is not None]
            results["sources"][slug] = {
                "status": "green" if traces and len(graded) == len(traces) else "not_green",
                "mean_score": (sum(t["score"] for t in graded) / len(graded)) if graded else None,
                "traces": traces,
            }

    fs_out, root = fsspec.core.url_to_fs(args.out)
    root = root.rstrip("/")
    fs_out.makedirs(root, exist_ok=True)
    with fs_out.open(f"{root}/lean_kernel.json", "wb") as fh:
        fh.write(json.dumps(results, indent=2).encode())
    print(json.dumps({k: v for k, v in results.items() if k != "sources"}, indent=2))
    for slug, rec in results.get("sources", {}).items():
        print(slug, rec["status"], rec["mean_score"], [t.get("status") for t in rec["traces"]])


if __name__ == "__main__":
    sys.exit(main())
