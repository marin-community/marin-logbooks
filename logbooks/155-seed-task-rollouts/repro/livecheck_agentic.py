#!/usr/bin/env python3
"""Live check of 3 seeded random tasks per agentic source on Daytona DATA org
using self-contained injected pi / opencode harnesses + GLM-5.3-Flash on Together,
with full build-context materialization (inline, hf://, GitHub) and grading."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

import fsspec
import pyarrow.parquet as pq
from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Image, Resources
from huggingface_hub import HfApi, hf_hub_download

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("livecheck_agentic")

SEED = 20261217
TOGETHER_BASE_URL = "https://api.together.xyz/v1"
TOGETHER_MODEL = "zai-org/GLM-5.3-Flash"
OPENCODE_URL = "https://github.com/anomalyco/opencode/releases/download/v2.6.3/opencode-linux-x64-baseline.tar.gz"
NODE_URL = "https://nodejs.org/dist/v22.14.0/node-v22.14.0-linux-x64.tar.xz"


def read_secret(name: str, required: bool = True) -> str:
    p = Path(f"/run/rigging/secrets/{name}")
    if p.is_file():
        return p.read_text(encoding="utf-8").strip()
    val = os.environ.get(name, "").strip()
    if not val and required:
        raise RuntimeError(f"Missing secret {name}")
    return val


def prepare_harness_bundles(cache_dir: Path) -> tuple[Path, Path]:
    """Download static opencode musl binary and build a portable node+pi tarball once on the pod."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    # 1. Static opencode binary
    oc_bin = cache_dir / "opencode"
    if not oc_bin.is_file():
        log.info("Downloading static opencode musl binary...")
        oc_tar = cache_dir / "opencode.tar.gz"
        urllib.request.urlretrieve(OPENCODE_URL, oc_tar)
        with tarfile.open(oc_tar, "r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile() and Path(m.name).name == "opencode":
                    f = tf.extractfile(m)
                    if f:
                        oc_bin.write_bytes(f.read())
                        oc_bin.chmod(0o755)
                        break
        assert oc_bin.is_file(), "Failed to extract opencode binary"
        log.info("Prepared static opencode binary (%d MB)", oc_bin.stat().st_size // (1024 * 1024))

    # 2. Portable Node.js + @mariozechner/pi-coding-agent bundle
    pi_tar = cache_dir / "pi_bundle.tar.gz"
    if not pi_tar.is_file():
        log.info("Building portable node + pi-coding-agent bundle...")
        node_txz = cache_dir / "node.tar.xz"
        urllib.request.urlretrieve(NODE_URL, node_txz)
        bundle_dir = cache_dir / "pi_bundle"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xJf", str(node_txz), "-C", str(bundle_dir), "--strip-components=1"], check=True)
        env = os.environ.copy()
        env["PATH"] = f"{bundle_dir / 'bin'}:{env.get('PATH', '')}"
        subprocess.run(
            [str(bundle_dir / "bin" / "npm"), "install", "-g", "--prefix", str(bundle_dir), "@mariozechner/pi-coding-agent"],
            env=env,
            check=True,
            timeout=180,
        )
        subprocess.run(["tar", "-czf", str(pi_tar), "-C", str(cache_dir), "pi_bundle"], check=True)
        log.info("Prepared portable pi bundle (%d MB)", pi_tar.stat().st_size // (1024 * 1024))

    return oc_bin, pi_tar


def together_chat(api_key: str, messages: list[dict[str, str]], max_tokens: int = 4096, json_mode: bool = False) -> str:
    payload: dict[str, Any] = {
        "model": TOGETHER_MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        f"{TOGETHER_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "marin-seedtasks/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    msg = body["choices"][0]["message"]
    content = str(msg.get("content") or "").strip()
    if not content:
        content = str(msg.get("reasoning") or msg.get("reasoning_content") or "").strip()
    return content


def grade_with_llm(api_key: str, task: str, grader_desc: str, response_text: str, workspace_summary: str) -> dict[str, Any]:
    prompt = (
        "You are a strict grading verifier. Evaluate whether the agent's response and workspace output "
        "satisfy the task and grader specification.\n"
        "Respond with valid JSON ONLY: {\"score\": 0 or 1, \"task_has_full_context\": true or false, "
        "\"reason\": \"one concise sentence\"}.\n\n"
        f"GRADER SPEC:\n{grader_desc}\n\n"
        f"TASK (truncated to 4000 chars):\n{task[:4000]}\n\n"
        f"AGENT OUTPUT (truncated to 4000 chars):\n{response_text[:4000]}\n\n"
        f"WORKSPACE SUMMARY:\n{workspace_summary[:1500]}"
    )
    raw = together_chat(api_key, [{"role": "user", "content": prompt}], max_tokens=4096, json_mode=True)
    m = re.search(r"\{[^{}]*\"score\"[^{}]*\}", raw, flags=re.S)
    if not m:
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.S)
        try:
            parsed = json.loads(cleaned)
        except Exception:
            sm = re.search(r'"score"\s*:\s*([01](?:\.\d+)?)', raw)
            parsed = {
                "score": float(sm.group(1)) if sm else 0.0,
                "task_has_full_context": "missing" not in raw.lower()[:300],
                "reason": raw[:280] if raw else "empty judge output",
            }
    else:
        parsed = json.loads(m.group(0))
    return {
        "grader_mode": "llm_judge",
        "score": float(parsed["score"]),
        "task_has_full_context": bool(parsed.get("task_has_full_context", True)),
        "reason": str(parsed.get("reason", ""))[:300],
    }


def materialize_build_context(row: dict[str, Any], td_path: Path, hf_token: str | None) -> dict[str, bytes]:
    """Materialize ENVIRONMENT_FILES (inline JSON, hf:// dir, or GitHub tarball) into td_path.
    Returns inline file map (rel_path -> bytes) for optional post-start upload into sandbox."""
    ef_raw = (row.get("ENVIRONMENT_FILES") or "").strip()
    inline_bytes: dict[str, bytes] = {}
    if not ef_raw:
        return inline_bytes

    if ef_raw.lstrip().startswith("{"):
        ef_map = json.loads(ef_raw)
        for rel_p, content in ef_map.items():
            clean_rel = str(rel_p).lstrip("/")
            raw = base64.b64decode(content[7:]) if (isinstance(content, str) and content.startswith("base64:")) else str(content).encode("utf-8")
            inline_bytes[clean_rel] = raw
            fp = td_path / clean_rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(raw)
            # Also place basename at root if Dockerfile COPYs without leading dir
            if "/" in clean_rel:
                base_fp = td_path / Path(clean_rel).name
                if not base_fp.exists():
                    base_fp.write_bytes(raw)
    elif ef_raw.startswith("hf://datasets/"):
        # Format: hf://datasets/<org>/<repo>@<rev>/<subpath>/
        rest = ef_raw[len("hf://datasets/"):]
        parts = rest.split("/", 2)
        repo_rev = parts[0] + "/" + parts[1]
        subpath = parts[2].strip("/") if len(parts) > 2 else ""
        repo, rev = repo_rev.split("@", 1)
        api = HfApi(token=hf_token or None)
        entries = list(api.list_repo_tree(repo_id=repo, revision=rev, repo_type="dataset", path_in_repo=subpath or None, recursive=True))
        for entry in entries:
            etype = type(entry).__name__
            epath = getattr(entry, "path", "")
            if etype != "RepoFile" or not epath:
                continue
            rel_str = epath[len(subpath):].lstrip("/") if subpath and epath.startswith(subpath) else epath
            if not rel_str:
                continue
            lp = hf_hub_download(repo_id=repo, filename=epath, revision=rev, repo_type="dataset", token=hf_token or None)
            dst = td_path / rel_str
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(lp, dst)
    elif ef_raw.startswith("https://codeload.github.com/"):
        tar_p = td_path / "_gh.tar.gz"
        urllib.request.urlretrieve(ef_raw, tar_p)
        with tarfile.open(tar_p, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                parts = Path(m.name).parts
                if len(parts) <= 1:
                    continue
                rel = Path(*parts[1:])
                dst = td_path / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                f = tf.extractfile(m)
                if f:
                    dst.write_bytes(f.read())
        tar_p.unlink(missing_ok=True)

    return inline_bytes


def run_harness_in_sandbox(
    sandbox: Any,
    harness: str,
    task_text: str,
    workdir: str,
    together_key: str,
    oc_bin: Path,
    pi_tar: Path,
    harness_timeout: int = 600,
) -> dict[str, Any]:
    wd = workdir if workdir and workdir.startswith("/") else "/tmp"
    sandbox.fs.upload_file(task_text.encode("utf-8"), "/tmp/seedtask_prompt.txt")

    if harness == "opencode":
        sandbox.process.exec("mkdir -p /tmp/bin /tmp/oc_home", timeout=15)
        sandbox.fs.upload_file(oc_bin.read_bytes(), "/tmp/bin/opencode")
        oc_cfg = json.dumps({
            "$schema": "https://opencode.ai/config.json",
            "provider": {
                "together": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Together",
                    "options": {"baseURL": TOGETHER_BASE_URL, "apiKey": "{env:TOGETHER_API_KEY}"},
                    "models": {TOGETHER_MODEL: {"name": "GLM-5.3-Flash"}},
                }
            },
            "model": f"together/{TOGETHER_MODEL}",
        })
        sandbox.fs.upload_file(oc_cfg.encode("utf-8"), "/tmp/oc_home/opencode.json")
        cmd = (
            f"chmod +x /tmp/bin/opencode && (cd {wd} 2>/dev/null || cd /); "
            "OPENCODE_CONFIG=/tmp/oc_home/opencode.json /tmp/bin/opencode run \"$(cat /tmp/seedtask_prompt.txt)\""
        )
        env = {"TOGETHER_API_KEY": together_key, "CI": "true", "HOME": "/tmp/oc_home"}
    else:
        sandbox.fs.upload_file(pi_tar.read_bytes(), "/tmp/pi_bundle.tar.gz")
        models_cfg = json.dumps({
            "providers": {
                "together": {
                    "baseUrl": TOGETHER_BASE_URL,
                    "apiKey": "TOGETHER_API_KEY",
                    "api": "openai-completions",
                    "models": [{
                        "id": TOGETHER_MODEL,
                        "name": "GLM-5.3-Flash",
                        "reasoning": True,
                        "contextWindow": 131072,
                        "maxTokens": 32768,
                    }],
                }
            }
        })
        sandbox.process.exec("mkdir -p /tmp/.pi/agent && tar -xzf /tmp/pi_bundle.tar.gz -C /tmp", timeout=60)
        sandbox.fs.upload_file(models_cfg.encode("utf-8"), "/tmp/.pi/agent/models.json")
        cmd = (
            f"export PATH=/tmp/pi_bundle/bin:$PATH HOME=/tmp; (cd {wd} 2>/dev/null || cd /); "
            f"pi --no-session --mode json --provider together --model {TOGETHER_MODEL} -p \"$(cat /tmp/seedtask_prompt.txt)\""
        )
        env = {"TOGETHER_API_KEY": together_key, "OPENAI_API_KEY": together_key, "OPENAI_BASE_URL": TOGETHER_BASE_URL, "CI": "true"}

    # Run detached inside sandbox and poll to avoid Daytona proxy HTTP 504 timeouts on long rollouts
    runner_script = (
        "#!/usr/bin/env bash\n"
        f"{cmd} >/tmp/harness.log 2>&1\n"
        "echo $? > /tmp/harness.exit\n"
    )
    sandbox.fs.upload_file(runner_script.encode("utf-8"), "/tmp/run_harness.sh")
    t0 = time.time()
    sandbox.process.exec("rm -f /tmp/harness.exit /tmp/harness.log && chmod +x /tmp/run_harness.sh && nohup bash /tmp/run_harness.sh >/dev/null 2>&1 &", env=env, timeout=30)
    exit_code: int | None = None
    while time.time() - t0 < harness_timeout:
        time.sleep(15)
        chk = sandbox.process.exec("cat /tmp/harness.exit 2>/dev/null || true", timeout=20)
        out_s = str(getattr(chk, "result", "") or "").strip()
        if out_s and out_s.lstrip("-").isdigit():
            exit_code = int(out_s)
            break
    if exit_code is None:
        sandbox.process.exec("pkill -f '/tmp/run_harness.sh|/tmp/bin/opencode|pi --no-session' 2>/dev/null || true", timeout=15)
        exit_code = 124
    elapsed = round(time.time() - t0, 2)
    log_res = sandbox.process.exec("tail -c 20000 /tmp/harness.log 2>/dev/null || true", timeout=20)
    raw_stdout = str(getattr(log_res, "result", "") or "")
    # If pi --mode json was used, extract assistant text/thinking/tool outputs into readable transcript
    if harness == "pi" and raw_stdout.strip():
        extracted: list[str] = []
        for ln in raw_stdout.splitlines():
            ln_s = ln.strip()
            if not ln_s.startswith("{"):
                continue
            try:
                ev = json.loads(ln_s)
            except Exception:
                continue
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else None
            if msg and msg.get("role") in ("assistant", "toolResult"):
                content = msg.get("content")
                if isinstance(content, list):
                    for blk in content:
                        if isinstance(blk, dict):
                            txt = blk.get("text") or blk.get("thinking") or ""
                            if txt:
                                extracted.append(str(txt))
                elif isinstance(content, str) and content:
                    extracted.append(content)
        if extracted:
            raw_stdout = "\n".join(extracted)
    ws = sandbox.process.exec(f"cd {wd} 2>/dev/null && (git status -s 2>/dev/null || ls -la | head -n 20)", timeout=15)
    return {
        "exit_code": exit_code,
        "stdout": raw_stdout[-12000:],
        "elapsed_sec": elapsed,
        "workspace_summary": str(getattr(ws, "result", "") or "")[:2000],
    }


def check_one_task(
    row: dict[str, Any],
    daytona: Daytona,
    together_key: str,
    hf_token: str | None,
    oc_bin: Path,
    pi_tar: Path,
    harness_timeout: int = 600,
) -> dict[str, Any]:
    trace: dict[str, Any] = {
        "task_id": row["TASK_ID"],
        "source": row["SOURCE"],
        "harness": row["HARNESS"],
        "workdir": row["WORKDIR"],
        "status": "unknown",
        "score": None,
        "cause": "",
    }
    try:
        env = json.loads(row["ENVIRONMENT"]) if row["ENVIRONMENT"] else {"type": "missing", "notes": "empty ENVIRONMENT"}
    except Exception as e:
        trace["status"] = "environment failed to build"
        trace["cause"] = f"Invalid ENVIRONMENT JSON: {e}"
        return trace

    if env.get("type") == "missing":
        trace["status"] = "environment failed to build"
        trace["cause"] = str(env.get("notes") or "No upstream Dockerfile or container image")
        return trace

    sandbox = None
    try:
        with tempfile.TemporaryDirectory(prefix="dt_build_") as td:
            td_path = Path(td)
            inline_bytes = materialize_build_context(row, td_path, hf_token)

            if env.get("type") == "dockerfile" and env.get("dockerfile"):
                build_dir = td_path / "environment" if (td_path / "environment").is_dir() else td_path
                # Ensure any sibling files (e.g. ProgramGym workspace.tar.gz in tests/) are available in build_dir
                for fp in td_path.rglob("*"):
                    if fp.is_file() and fp.parent != build_dir and fp.name != "Dockerfile":
                        dst = build_dir / fp.name
                        if not dst.exists():
                            shutil.copy2(fp, dst)
                df_path = build_dir / "Dockerfile"
                # Rewrite ADD <tarball> <dest> -> COPY + tar -xzf (daytona's parser only stages COPY, not ADD)
                # and expand multi-source COPY lines so every file is staged.
                expanded_lines: list[str] = []
                for ln in env["dockerfile"].splitlines():
                    stripped = ln.strip()
                    m_add = re.match(r"^ADD\s+(\S+\.tar\.gz|\S+\.tgz)\s+(\S+)\s*$", stripped, flags=re.I)
                    if m_add:
                        src_tar, dest_dir = m_add.group(1), m_add.group(2)
                        tar_name = Path(src_tar).name
                        expanded_lines.append(f"COPY {src_tar} /tmp/{tar_name}")
                        expanded_lines.append(f"RUN mkdir -p {dest_dir} && tar -xzf /tmp/{tar_name} -C {dest_dir} && rm -f /tmp/{tar_name}")
                        continue
                    if re.match(r"^COPY\s+", stripped, flags=re.I) and "--from=" not in stripped.lower() and not stripped.startswith("COPY ["):
                        toks = stripped.split()
                        flags = [t for t in toks[1:] if t.startswith("--")]
                        args = [t for t in toks[1:] if not t.startswith("--")]
                        if len(args) >= 3:
                            dest = args[-1]
                            flag_s = (" " + " ".join(flags)) if flags else ""
                            for src in args[:-1]:
                                expanded_lines.append(f"COPY{flag_s} {src} {dest}")
                            continue
                    if "/bin/bash /tmp/harbor_prepare_download_env.sh" in ln:
                        ln = ln.replace(
                            "/bin/bash /tmp/harbor_prepare_download_env.sh",
                            "(/bin/bash /tmp/harbor_prepare_download_env.sh || touch /etc/profile.d/programgym_download_env.sh)",
                        )
                    expanded_lines.append(ln)
                df_path.write_text("\n".join(expanded_lines) + "\n", encoding="utf-8")
                img = Image.from_dockerfile(str(df_path))
                auto_stop = max(15, (harness_timeout // 60) + 10)
                params = CreateSandboxFromImageParams(image=img, resources=Resources(cpu=2, memory=4), auto_stop_interval=auto_stop)
                sandbox = daytona.create(params, timeout=300)
            elif env.get("image"):
                auto_stop = max(15, (harness_timeout // 60) + 10)
                params = CreateSandboxFromImageParams(image=env["image"], resources=Resources(cpu=2, memory=4), auto_stop_interval=auto_stop)
                sandbox = daytona.create(params, timeout=180)
            else:
                trace["status"] = "environment failed to build"
                trace["cause"] = "Neither dockerfile nor image present in ENVIRONMENT"
                return trace

            # Upload inline ENVIRONMENT_FILES into sandbox (e.g. /setup_files/calibforge-initialize.sh)
            if inline_bytes:
                for rel_p, raw_b in inline_bytes.items():
                    target_p = "/" + rel_p.lstrip("/")
                    parent_p = str(Path(target_p).parent)
                    sandbox.process.exec(f"mkdir -p '{parent_p}'", timeout=15)
                    sandbox.fs.upload_file(raw_b, target_p)
            elif env.get("type") == "image":
                # For prebuilt image sandboxes (e.g. automation-adapter-envs), upload materialized
                # ENVIRONMENT_FILES (e.g. inputs/merger_agreement.docx) into workdir.
                wd_target = (row.get("WORKDIR") or "/workspace").rstrip("/") or "/workspace"
                for fp in td_path.rglob("*"):
                    if fp.is_file() and fp.name != "Dockerfile":
                        rel = fp.relative_to(td_path)
                        target_p = f"{wd_target}/{rel.as_posix()}"
                        parent_p = str(Path(target_p).parent)
                        sandbox.process.exec(f"mkdir -p '{parent_p}'", timeout=15)
                        sandbox.fs.upload_file(fp.read_bytes(), target_p)

            if env.get("setup"):
                setup_res = sandbox.process.exec(env["setup"], timeout=300)
                if getattr(setup_res, "exit_code", 0) != 0:
                    trace["status"] = "environment failed to build"
                    trace["cause"] = f"Setup command exited {setup_res.exit_code}: {str(getattr(setup_res, 'result', ''))[-400:]}"
                    return trace

        h_res = run_harness_in_sandbox(sandbox, row["HARNESS"], row["TASK"], row["WORKDIR"], together_key, oc_bin, pi_tar, harness_timeout=harness_timeout)
        trace["harness_result"] = h_res
        if h_res["exit_code"] != 0 or not h_res["stdout"].strip():
            trace["status"] = "harness error"
            trace["cause"] = f"{row['HARNESS']} exited {h_res['exit_code']}: {h_res['stdout'][-350:]}"
            return trace

        try:
            g_res = grade_with_llm(together_key, row["TASK"], row["GRADER"], h_res["stdout"], h_res["workspace_summary"])
            trace["grade"] = g_res
            trace["score"] = g_res["score"]
            if not g_res["task_has_full_context"]:
                trace["status"] = "task missing context"
                trace["cause"] = g_res["reason"]
            else:
                trace["status"] = "ran OK"
                trace["cause"] = g_res["reason"]
        except Exception as ge:
            trace["status"] = "grader error"
            trace["cause"] = f"{type(ge).__name__}: {str(ge)[:250]}"
            return trace

    except Exception as e:
        trace["status"] = "environment failed to build"
        trace["cause"] = f"Daytona error ({type(e).__name__}): {str(e)[:350]}"
        trace["traceback"] = traceback.format_exc()[-800:]
    finally:
        if sandbox is not None:
            try:
                daytona.delete(sandbox)
            except Exception:
                pass
    return trace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s3-v2-prefix", required=True)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--n-tasks", type=int, default=3)
    parser.add_argument("--harness-timeout", type=int, default=600)
    args = parser.parse_args()

    daytona_key = read_secret("DAYTONA_DATA_API_KEY")
    together_key = read_secret("TOGETHER_API_KEY")
    hf_token = read_secret("HF_TOKEN", required=False) or None
    daytona = Daytona(DaytonaConfig(api_key=daytona_key))

    oc_bin, pi_tar = prepare_harness_bundles(Path("/tmp/harness_cache"))

    fs, v2_root = fsspec.core.url_to_fs(args.s3_v2_prefix)
    v2_root = v2_root.rstrip("/")
    out_dir = f"{v2_root}/livecheck/agentic"
    fs.makedirs(out_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lc_agentic_") as td:
        local_pq = Path(td) / "seed_tasks.parquet"
        fs.get_file(f"{v2_root}/seed_tasks.parquet", str(local_pq))
        tbl = pq.read_table(local_pq)

    by_src: dict[str, list[int]] = {}
    srcs = tbl["SOURCE"].to_pylist()
    backs = tbl["BACKEND"].to_pylist()
    tids = tbl["TASK_ID"].to_pylist()
    for i, (s, b, tid) in enumerate(zip(srcs, backs, tids)):
        if b != "daytona:data":
            continue
        slug = tid.split(":", 1)[0]
        if args.only and slug not in args.only and s not in args.only:
            continue
        by_src.setdefault(slug, []).append(i)

    log.info("Running agentic live-check v4 on %d sources (3 tasks each)", len(by_src))

    for slug in sorted(by_src):
        idxs = by_src[slug]
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{SEED}:livecheck:{slug}".encode()).digest()[:8], "big"))
        picked = sorted(rng.sample(idxs, min(args.n_tasks, len(idxs))))
        rows = tbl.take(picked).to_pylist()

        traces = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.n_tasks, args.workers)) as ex:
            futs = [ex.submit(check_one_task, r, daytona, together_key, hf_token, oc_bin, pi_tar, args.harness_timeout) for r in rows]
            for fut in concurrent.futures.as_completed(futs):
                traces.append(fut.result())

        statuses = [t["status"] for t in traces]
        scores = [t["score"] for t in traces if t["score"] is not None]
        rec = {
            "slug": slug,
            "source": rows[0]["SOURCE"],
            "n_tasks": len(traces),
            "statuses": statuses,
            "scores": scores,
            "mean_score": (sum(scores) / len(scores)) if scores else None,
            "traces": traces,
        }
        with fs.open(f"{out_dir}/{slug}.json", "wb") as f:
            f.write(json.dumps(rec, indent=2).encode("utf-8"))
        log.info("[%s] statuses=%s scores=%s cause0=%s", slug, statuses, scores, traces[0].get("cause", "")[:140])

    log.info("=== AGENTIC LIVECHECK V4 DONE: %d sources ===", len(by_src))


if __name__ == "__main__":
    main()
