#!/usr/bin/env python3
"""Lean kernel check for the fuzzed ProofNet rows.

The rubric judge cannot verify a Lean proof, so this runs the real check: a Daytona sandbox from
the pinned Lean 4 toolchain, Mathlib at the commit the grader image pins, and `lean` on a file
that holds the task's frozen theorem with the model's tactic proof in place of `sorry`.
A proof that compiles without `sorry` scores 1; anything else scores 0; a proof that does not
compile is a 0, and only a broken sandbox or missing toolchain is an error.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from daytona import Daytona, DaytonaConfig, Resources

try:  # Daytona 0.x exports the sandbox API at the package root.
    from daytona import CreateSandboxFromImageParams, Image  # type: ignore[attr-defined]
except ImportError:  # Daytona 2.x moved it into the v0 namespace.
    from daytona.v0 import CreateSandboxFromImageParams, Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("leancheck")

SECRET_DIR = Path("/run/rigging/secrets")
LEAN_IMAGE = "python:3.12-slim"
MATHLIB_COMMIT = "d13f23b723b8a846827a245b89c10fc7d3f11612"
TOOLCHAIN = "leanprover/lean4:v4.34.1"
TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
MODEL = "zai-org/GLM-5.3-Flash"
SHIPPED = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2/seed_tasks.parquet"
SLUG = "marcusm117_proofnet_verified_fuzzed"
N_TASKS = 3


class SandboxClient:
    def __init__(self, client: Daytona) -> None:
        self._impl = client.v0 if hasattr(client, "v0") else client

    def create(self, params, timeout: float = 300):
        return self._impl.create(params, timeout=timeout)

    def delete(self, sandbox) -> None:
        return self._impl.delete(sandbox)


def secret(name: str) -> str:
    path = SECRET_DIR / name
    if path.is_file():
        text = path.read_text().strip()
        return text.split("=", 1)[1].strip() if text.startswith(f"{name}=") else text
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"missing secret {name}")
    return value


def chat(prompt: str, max_tokens: int = 32768) -> str:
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


def extract_signature(task: str) -> str:
    m = re.search(r"```lean4\n(.*?)```", task, flags=re.S)
    block = m.group(1) if m else task
    m2 = re.search(r"(theorem\s+.*)", block, flags=re.S)
    return m2.group(1).strip() if m2 else ""


def proof_body(reply: str) -> str:
    bodies = re.findall(r"```lean4\n(.*?)```", reply, flags=re.S)
    body = bodies[0] if bodies else reply
    body = body.strip()
    body = re.sub(r"^import\s+Mathlib\s*$", "", body, flags=re.M)
    m = re.search(r"theorem\s+.*?:=\s*by\s*(.*)$", body, flags=re.S)
    if m:
        body = m.group(1)
    return body.strip()


def run(sandbox, command: str, timeout: int) -> tuple[int, str]:
    res = sandbox.process.exec(command, timeout=timeout)
    out = f"{getattr(res, 'result', '') or ''}"
    return int(getattr(res, "exit_code", 1) or 0), out[-3000:]


def main() -> None:
    import io

    import fsspec
    import pyarrow.parquet as pq

    fs, path = fsspec.core.url_to_fs(SHIPPED)
    tbl = pq.read_table(io.BytesIO(fs.cat_file(path)), columns=["TASK", "TASK_ID"])
    rows: list[dict[str, Any]] = []
    for task, tid in zip(tbl["TASK"].to_pylist(), tbl["TASK_ID"].to_pylist()):
        if (tid or "").startswith(SLUG) and len(rows) < N_TASKS:
            rows.append({"task": task or "", "task_id": tid or ""})
    log.info("selected %d ProofNet rows", len(rows))

    client = SandboxClient(Daytona(DaytonaConfig(api_key=secret("DAYTONA_DATA_API_KEY"))))
    # The Lean + Mathlib image unpacks to about 15 GB, more than a Daytona sandbox's default disk.
    sandbox = client.create(
        CreateSandboxFromImageParams(
            image=Image.base(LEAN_IMAGE),
            resources=Resources(cpu=4, memory=8, disk=10),
            env_vars={
                "ELAN_HOME": "/opt/elan",
                "PATH": "/opt/elan/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "DEBIAN_FRONTEND": "noninteractive",
            },
            auto_stop_interval=120,
        ),
        timeout=900,
    )
    traces: list[dict[str, Any]] = []
    try:
        setup = (
            "set -e; export ELAN_HOME=/opt/elan; export PATH=/opt/elan/bin:$PATH; "
            "apt-get update -qq && apt-get install -y -qq git curl ca-certificates >/dev/null; "
            "mkdir -p /opt/lean && cd /opt/lean && "
            "curl -fsSL https://github.com/leanprover/elan/releases/download/v4.2.4/elan-x86_64-unknown-linux-gnu.tar.gz -o /tmp/elan.tgz && "
            "tar -xzf /tmp/elan.tgz -C /tmp elan-init && /tmp/elan-init -y --default-toolchain none --no-modify-path && "
            "test -x /opt/elan/bin/elan && "
            f"git init -q mathlib && cd mathlib && git fetch -q --depth 1 https://github.com/leanprover-community/mathlib4.git {MATHLIB_COMMIT} && "
            "git checkout -q FETCH_HEAD && elan default \"$(cat lean-toolchain)\" && lake exe cache get && "
            "mkdir -p /work && cd /work && printf 'import Mathlib\\ntheorem ok (n : Nat) : n + 0 = n := by simp\\n' > ok.lean && "
            "LEAN_PATH=\"$(cd /opt/lean/mathlib && lake env printenv LEAN_PATH)\" lean ok.lean"
        )
        for step, cmd, tmo in (
            ("setup", setup, 3600),
        ):
            code, out = run(sandbox, cmd, tmo)
            log.info("[%s] exit=%s %s", step, code, out.replace("\n", " ")[:400])
            if code != 0 and step == "setup":
                traces.append({"step": step, "status": "environment_error", "cause": out[-600:]})
                print(json.dumps(traces, indent=2))
                return

        for row in rows:
            sig = extract_signature(row["task"])
            if not sig:
                traces.append({"task_id": row["task_id"], "status": "task missing context", "cause": "no Lean signature in the task text"})
                continue
            prompt = (
                "Complete this Lean 4 theorem. Reply with exactly one lean4 code block containing the full "
                "theorem with your proof in place of `sorry`. Do not use `sorry`, `admit` or extra axioms.\n\n"
                f"```lean4\nimport Mathlib\n{sig}\n```"
            )
            try:
                reply = chat(prompt)
            except Exception as exc:  # noqa: BLE001 - a model failure is recorded per task
                traces.append({"task_id": row["task_id"], "status": "model_error", "cause": f"{type(exc).__name__}: {exc}"[:300]})
                continue
            if not reply.strip():
                traces.append({"task_id": row["task_id"], "status": "model_error", "cause": "empty reply"})
                continue
            body = proof_body(reply)
            statement = re.sub(r"theorem\s+.*", "", sig, flags=re.S)
            theorem_head = sig.split(":= by")[0].strip()
            proof_file = f"import Mathlib\n{theorem_head} := by\n{body}\n"
            escaped = proof_file.replace("\\", "\\\\").replace("'", "'\\''")
            code, out = run(
                sandbox,
                "cd /work && printf '%s' '" + escaped + "' > proof.lean && "
                'LEAN_PATH="$(cd /opt/lean/mathlib && lake env printenv LEAN_PATH)" lean proof.lean',
                1800,
            )
            ok = code == 0 and "sorry" not in out.lower() and "error" not in out.lower()
            traces.append(
                {
                    "task_id": row["task_id"],
                    "status": "ran OK",
                    "score": 1.0 if ok else 0.0,
                    "lean_exit": code,
                    "cause": "compiled without sorry" if ok else out.replace("\n", " ")[-600:],
                    "proof_chars": len(proof_file),
                }
            )
            log.info("[%s] lean exit=%s score=%s", row["task_id"], code, 1.0 if ok else 0.0)
    finally:
        try:
            client.delete(sandbox)
        except Exception:  # noqa: BLE001 - cleanup must not mask results
            pass
    fs_out, root = fsspec.core.url_to_fs("s3://marin-rno2a/marin/users/benfeuer/seedtasks/seedpartner-livecheck/leancheck")
    root = root.rstrip("/")
    fs_out.makedirs(root, exist_ok=True)
    with fs_out.open(f"{root}/proofnet_leancheck.json", "wb") as fh:
        fh.write(json.dumps({"model": MODEL, "toolchain": TOOLCHAIN, "mathlib": MATHLIB_COMMIT, "traces": traces}, indent=2).encode())
    print(json.dumps(traces, indent=2)[:4000])


if __name__ == "__main__":
    sys.exit(main())
