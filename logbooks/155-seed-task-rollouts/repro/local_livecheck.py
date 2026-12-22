#!/usr/bin/env python3
"""Run real agentic tasks on Shellbox's LOCAL backend inside an Iris CPU job.

For each source: take one seeded task from the published parquet, prepare its base image into an
OCI layout with skopeo, start a LOCAL image guest as root in bubblewrap, upload the task's inline
files and a bundled pi/opencode harness, run GLM-5.3-Flash on Together, and grade the result.
Every trace here is evidence for the LOCAL-versus-Daytona verdict of that source.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import os
import random
import re
import shutil
import subprocess
import shlex
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from shellbox.backends.local.machine import LocalMachineFactory
from shellbox.image import RegistryImage, prepared_image_config, prepare_image
from shellbox.machine import Command, MachineSpec, NetworkPolicy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("local_livecheck")

MODEL = "zai-org/GLM-5.3-Flash"
TOGETHER_URL = "https://api.together.xyz/v1/chat/completions"
SECRET_DIR = Path("/run/rigging/secrets")
CACHE = Path("/tmp/shellbox-images")
HARNESS = Path("/tmp/harness")
OPENCODE_URL = "https://github.com/anomalyco/opencode/releases/download/v2.6.3/opencode-linux-x64-baseline.tar.gz"
NODE_URL = "https://nodejs.org/dist/v22.14.0/node-v22.14.0-linux-x64.tar.xz"
SEED = 20261218
SHIPPED = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/20261217-v2/seed_tasks.parquet"


def secret(name: str) -> str:
    path = SECRET_DIR / name
    if path.is_file():
        text = path.read_text().strip()
        return text.split("=", 1)[1].strip() if text.startswith(f"{name}=") else text
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"missing secret {name}")
    return value


def sh(cmd: str, timeout: int = 1800, cwd: Path | None = None) -> tuple[int, str]:
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    return res.returncode, (res.stdout + res.stderr)[-2000:]


def install_host_tools() -> bool:
    sh("apt-get update -qq && apt-get install -y -qq bubblewrap umoci skopeo ca-certificates xz-utils", 1800)
    ok = all(sh(f"command -v {t}")[0] == 0 for t in ("bwrap", "umoci", "skopeo"))
    log.info("host tools ready: %s", ok)
    return ok


def prepare_harness() -> tuple[Path, Path]:
    HARNESS.mkdir(parents=True, exist_ok=True)
    oc = HARNESS / "opencode"
    if not oc.exists():
        sh(f"curl -fsSL {OPENCODE_URL} -o /tmp/oc.tgz && tar -xzf /tmp/oc.tgz -C {HARNESS} && "
           f"chmod +x {HARNESS}/opencode", 900)
    pi_tar = HARNESS / "pi_bundle.tar.gz"
    if not pi_tar.exists():
        bundle = HARNESS / "pi_bundle"
        bundle.mkdir(exist_ok=True)
        sh(f"curl -fsSL {NODE_URL} -o /tmp/node.tar.xz && tar -xJf /tmp/node.tar.xz -C {bundle} --strip-components=1", 900)
        env_path = f"{bundle / 'bin'}:{os.environ.get('PATH', '')}"
        subprocess.run(
            [str(bundle / "bin" / "npm"), "install", "-g", "--prefix", str(bundle), "@mariozechner/pi-coding-agent"],
            env={**os.environ, "PATH": env_path},
            check=True,
            capture_output=True,
            timeout=600,
        )
        sh(f"tar -czf {pi_tar} -C {HARNESS} pi_bundle", 600)
    log.info("harness ready: opencode=%s pi=%s", oc.exists(), pi_tar.exists())
    return oc, pi_tar


def resolve_digest(reference: str) -> str:
    if "@sha256:" in reference:
        return reference
    ref = reference if "/" in reference.split(":")[0] else f"docker.io/library/{reference}"
    for _ in range(3):
        code, out = sh(
            f"skopeo inspect --format '{{{{.Digest}}}}' --override-os linux --override-arch amd64 docker://{ref}", 300
        )
        for line in out.splitlines():
            if line.strip().startswith("sha256:"):
                return f"{ref}@{line.strip()}"
        time.sleep(2)
    raise RuntimeError(f"cannot resolve a digest for {reference}: {out[-200:]}")


def authfile(reference: str) -> Path | None:
    """Skopeo authfile for the private Hugging Face registry, otherwise None."""
    if "cr.hf.co" not in reference:
        return None
    token = ""
    try:
        token = secret("HF_TOKEN")
    except RuntimeError:
        token = os.environ.get("HF_TOKEN", "")
    if not token:
        return None
    import base64

    path = Path("/tmp/skopeo-auth.json")
    credentials = base64.b64encode(f"hf:{token}".encode()).decode()
    path.write_text(json.dumps({"auths": {"cr.hf.co": {"auth": credentials}}}))
    return path


def recompressed_if_needed(prepared, reference: str, trace: dict[str, Any]):
    """Copy the image again with gzip layers when its own layers are zstd, which umoci cannot unpack."""
    import shutil

    layout = prepared.layout
    index = json.loads((layout / "index.json").read_text())
    manifest = json.loads((layout / "blobs/sha256" / index["manifests"][0]["digest"].split(":")[1]).read_bytes())
    mediatypes = {layer.get("mediaType", "") for layer in manifest.get("layers", [])}
    if not any("zstd" in media for media in mediatypes):
        return prepared
    from shellbox.image import PreparedImage

    target = CACHE / f"{prepared.manifest_digest.replace(':', '-')}-gzip"
    if not (target / "index.json").exists():
        shutil.rmtree(target, ignore_errors=True)
        code, out = sh(f"skopeo --insecure-policy --override-os linux --override-arch amd64 copy "
                       f"--dest-compress-format gzip docker://{reference} oci:{target}:image", 1800)
        if code != 0:
            trace["recompress_error"] = out[-300:]
            return prepared
    index = json.loads((target / "index.json").read_text())
    trace["recompressed_from_zstd"] = True
    return PreparedImage(target, index["manifests"][0]["digest"], prepared.source)


def workload_user(image_user: str) -> str:
    """The uid:gid the image expects, or "" for root images."""
    user = image_user.strip()
    if not user or user in ("0", "0:0", "root", "root:root"):
        return ""
    name, _, group = user.partition(":")
    if name == "jovyan":
        return "1000:100"
    if name.isdigit():
        return f"{name}:{group or name}"
    return ""


def stage_hf_files(reference: str, workdir: str) -> list[tuple[str, bytes]]:
    """Materialise an hf:// task directory into the guest below the task's workdir."""
    from huggingface_hub import HfApi, hf_hub_download

    body = reference[len("hf://datasets/"):]
    repo, _, rest = body.partition("@")
    rev, _, path = rest.partition("/")
    api = HfApi(token=secret("HF_TOKEN"))
    tree = api.list_repo_tree(repo, path_in_repo=path or None, revision=rev, repo_type="dataset", recursive=True)
    files: list[tuple[str, bytes]] = []
    for entry in tree:
        if not hasattr(entry, "size") or entry.size is None:
            continue
        if entry.size > 120_000_000:
            continue
        local = hf_hub_download(repo, entry.path, revision=rev, repo_type="dataset", token=secret("HF_TOKEN"))
        rel = entry.path[len(path):].lstrip("/") if path and entry.path.startswith(path) else entry.path
        files.append((f"{workdir.rstrip('/')}/{rel}", Path(local).read_bytes()))
        if len(files) >= 40:
            break
    if not files:
        files.append((f"{workdir.rstrip('/')}/.hf_empty", b"no files under the task directory"))
    return files


SOURCE_SETUP: dict[str, str] = {
    "birdsql_six_gym_pg_1_5": (
        "mkdir -p /var/lib/postgresql/data /var/run/postgresql /tmp/pg && chown -R postgres:postgres /var/lib/postgresql /var/run/postgresql && "
        "(su postgres -c 'test -s /var/lib/postgresql/data/PG_VERSION' || su postgres -c "
        "'initdb -D /var/lib/postgresql/data -A trust' > /tmp/initdb.log 2>&1) ; "
        "(su postgres -c 'pg_ctl -D /var/lib/postgresql/data -o \"-c listen_addresses=127.0.0.1 -c unix_socket_directories=/var/run/postgresql\" -l /tmp/pg.log start' || true) ; "
        "sleep 4 ; "
        "for f in $(find /workspace /app -name '*.sql' 2>/dev/null | head -5) ; do su postgres -c \"psql -q -f $f\" >> /tmp/pgload.log 2>&1 || true ; done ; "
        "su postgres -c 'psql -l' | head -20"
    ),
}


def source_setup(slug: str, workload: str) -> list[str]:
    snippet = SOURCE_SETUP.get(slug)
    return [snippet] if snippet else []


def judge(task: str, response: str, grader: str, workspace: str) -> dict[str, Any]:
    prompt = (
        "You are a strict grading verifier. Evaluate whether the agent's response and workspace output satisfy "
        "the task and grader specification. Respond with valid JSON ONLY: "
        '{"score": 0 or 1, "task_has_full_context": true or false, "reason": "one sentence"}.\n\n'
        f"GRADER SPEC:\n{grader}\n\nTASK:\n{task[:8000]}\n\nAGENT OUTPUT:\n{response[:8000]}\n\nWORKSPACE:\n{workspace[:1500]}"
    )
    body = json.dumps(
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 4096,
            "reasoning_effort": "low",
        }
    ).encode()
    req = urllib.request.Request(
        TOGETHER_URL,
        data=body,
        headers={"Authorization": f"Bearer {secret('TOGETHER_API_KEY')}", "Content-Type": "application/json", "User-Agent": "curl/8.0"},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        raw = json.loads(resp.read().decode())["choices"][0]["message"].get("content") or ""
    for candidate in re.findall(r"\{[^{}]*\"score\"[^{}]*\}", raw, flags=re.S):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    m = re.search(r'"score"\s*:\s*([01])', raw)
    if m:
        return {"score": int(m.group(1)), "task_has_full_context": True, "reason": "score read from a malformed judge reply"}
    raise RuntimeError(f"judge returned no score: {raw[:160]!r}")


async def run_one(factory: LocalMachineFactory, row: dict[str, Any], oc: Path, pi_tar: Path, online: bool) -> dict[str, Any]:
    trace: dict[str, Any] = {"task_id": row["TASK_ID"], "source": row["SOURCE"], "harness": row["HARNESS"], "image": "", "status": "unknown"}
    try:
        env = json.loads(row["ENVIRONMENT"] or "{}")
    except json.JSONDecodeError:
        env = {}
    if env.get("type") == "missing":
        trace.update(status="no environment", cause=str(env.get("notes") or "source ships none"))
        return trace
    base = (env.get("image") or "").strip()
    if not base:
        trace.update(status="no image", cause="environment names no base image")
        return trace
    trace["image"] = base
    ref = resolve_digest(base)
    try:
        prepared = prepare_image(RegistryImage(ref), CACHE, authfile=authfile(base))
    except Exception as exc:  # noqa: BLE001 - recorded as evidence
        trace.update(status="image unavailable", cause=f"{type(exc).__name__}: {exc}"[:300])
        return trace
    prepared = recompressed_if_needed(prepared, ref, trace)
    image_user = ""
    try:
        cfg = prepared_image_config(prepared).get("config") or {}
        image_user = str(cfg.get("User") or "")
    except Exception:  # noqa: BLE001 - a missing config means root
        image_user = ""
    policy = NetworkPolicy.ALLOW if online else NetworkPolicy.DENY
    machine = None
    try:
        machine = await factory.create(MachineSpec(source=prepared, network=policy))
    except Exception as exc:  # noqa: BLE001 - recorded as evidence
        trace.update(status="local start failed", cause=f"{type(exc).__name__}: {exc}"[:300])
        return trace
    try:
        wd = row["WORKDIR"] if (row["WORKDIR"] or "").startswith("/") else "/tmp"
        files: list[tuple[str, bytes]] = []
        ef = (row["ENVIRONMENT_FILES"] or "").strip()
        if ef.startswith("hf://"):
            try:
                files.extend(stage_hf_files(ef, row.get("WORKDIR") or "/workspace"))
            except Exception as exc:  # noqa: BLE001 - staging failure is evidence
                trace["hf_stage_error"] = f"{type(exc).__name__}: {exc}"[:250]
        elif ef.startswith("{"):
            try:
                for rel, content in json.loads(ef).items():
                    path = "/" + str(rel).lstrip("/")
                    files.append((path, str(content).encode() if not str(content).startswith("base64:") else __import__("base64").b64decode(str(content)[7:])))
            except Exception as exc:  # noqa: BLE001 - a broken build context is evidence
                trace["env_files_error"] = str(exc)[:200]
        files.append(("/tmp/seedtask_prompt.txt", row["TASK"].encode()))
        files.append(("/tmp/bin/opencode", oc.read_bytes()))
        files.append(("/tmp/pi_bundle.tar.gz", pi_tar.read_bytes()))
        await machine.upload_files(files)
        # A Shellbox that honours the image's own USER runs the command as that user already; the
        # wrapper below is only for a backend that starts every guest as root.
        native_user = os.environ.get("LOCAL_NATIVE_IMAGE_USER") == "1"
        workload = "" if native_user else workload_user(image_user)
        setup: list[str] = [f"mkdir -p /tmp/bin /tmp/oc_home /tmp/.pi/agent {wd}"]
        if row["HARNESS"] == "opencode":
            cfg = {
                "$schema": "https://opencode.ai/config.json",
                "provider": {
                    "together": {
                        "npm": "@ai-sdk/openai-compatible",
                        "name": "Together",
                        "options": {"baseURL": TOGETHER_URL.rsplit("/chat", 1)[0], "apiKey": "{env:TOGETHER_API_KEY}"},
                        "models": {MODEL: {"name": "GLM-5.3-Flash"}},
                    }
                },
                "model": f"together/{MODEL}",
            }
            files = [("/tmp/oc_home/opencode.json", json.dumps(cfg).encode())]
            await machine.upload_files(files)
            command = (
                f"chmod +x /tmp/bin/opencode && cd {wd} && "
                'OPENCODE_CONFIG=/tmp/oc_home/opencode.json /tmp/bin/opencode run "$(cat /tmp/seedtask_prompt.txt)" 2>&1'
            )
            env_vars = {"TOGETHER_API_KEY": secret("TOGETHER_API_KEY"), "HOME": "/tmp/oc_home", "CI": "true"}
        else:
            models = {
                "providers": {
                    "together": {
                        "baseUrl": TOGETHER_URL.rsplit("/chat", 1)[0],
                        "apiKey": "TOGETHER_API_KEY",
                        "api": "openai-completions",
                        "models": [{"id": MODEL, "name": "GLM-5.3-Flash"}],
                    }
                }
            }
            await machine.upload_files([("/tmp/.pi/agent/models.json", json.dumps(models).encode())])
            command = (
                "tar --no-same-owner -xzf /tmp/pi_bundle.tar.gz -C /tmp && export PATH=/tmp/pi_bundle/bin:$PATH HOME=/tmp && "
                f'cd {wd} && pi --provider together --model {MODEL} -p "$(cat /tmp/seedtask_prompt.txt)" 2>&1'
            )
            env_vars = {
                "TOGETHER_API_KEY": secret("TOGETHER_API_KEY"),
                "OPENAI_API_KEY": secret("TOGETHER_API_KEY"),
                "OPENAI_BASE_URL": TOGETHER_URL.rsplit("/chat", 1)[0],
                "CI": "true",
            }
        if workload:
            arg_string = " ".join(f"{k}={shlex.quote(v)}" for k, v in env_vars.items())
            uid, _, gid = workload.partition(":")
            command = (
                f"setpriv --reuid={uid} --regid={gid or uid} --clear-groups "
                f"env {arg_string} HOME={('$HOME' if 'jovyan' not in workload else '/home/jovyan')} "
                f"/bin/sh -c {shlex.quote(command)}"
            )
            env_vars = {}
        if native_user:
            setup.append("chmod -R a+rX /tmp/seedtask_prompt.txt /tmp/bin /tmp/pi_bundle.tar.gz /tmp/.pi 2>/dev/null || true")
        if workload:
            # The image's own user must own the staged files and the workdir it writes to.
            setup.append(f"chown -R {workload} {wd} /tmp/seedtask_prompt.txt 2>/dev/null || true")
            setup.append(f"chmod -R a+rX /tmp/seedtask_prompt.txt /tmp/bin /tmp/pi_bundle.tar.gz 2>/dev/null || true")
        setup.extend(source_setup(row["SOURCE"], workload))
        setup_res = await machine.run(Command(("/bin/sh", "-c", " && ".join(setup)), timeout=180))
        started = time.time()
        res = await machine.run(Command(("/bin/sh", "-c", command), env=env_vars, timeout=600))
        out = res.stdout.decode(errors="replace")
        err = res.stderr.decode(errors="replace")
        ws = await machine.run(Command(("/bin/sh", "-c", f"cd {wd} && (ls -la | head -20)")))
        trace.update(
            exit_code=res.exit_code,
            elapsed_sec=round(time.time() - started, 1),
            output_chars=len(out),
            output_tail=out[-600:],
            stderr_tail=err[-300:],
            workspace=ws.stdout.decode(errors="replace")[:1200],
        )
        if res.exit_code != 0 or not out.strip():
            trace.update(status="harness error", cause=f"exit {res.exit_code}: {out[-200:] or err[-200:]}")
            return trace
        try:
            grade = judge(row["TASK"], out, row["GRADER"], trace["workspace"])
        except Exception as exc:  # noqa: BLE001 - a grader failure is evidence too
            trace.update(status="grader error", cause=f"{type(exc).__name__}: {exc}"[:250])
            return trace
        trace["grade"] = grade
        trace["score"] = grade.get("score")
        trace["status"] = "ran OK" if grade.get("task_has_full_context", True) else "task missing context"
        trace["cause"] = str(grade.get("reason", ""))[:300]
    except Exception as exc:  # noqa: BLE001 - one task must not stop the loop
        trace.update(status="local run failed", cause=f"{type(exc).__name__}: {exc}"[:300])
    finally:
        try:
            await machine.close()
        except Exception:  # noqa: BLE001 - cleanup must not mask results
            pass
    return trace


async def main() -> None:
    import fsspec
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--online", action="store_true", help="allow guest network access")
    parser.add_argument("--per-source", type=int, default=1)
    parser.add_argument("--image-overrides", default="", help="JSON file mapping slug to a digest-pinned image reference")
    args = parser.parse_args()

    if not install_host_tools():
        raise RuntimeError("host tools missing")
    oc, pi_tar = prepare_harness()

    fs, path = fsspec.core.url_to_fs(SHIPPED)
    tbl = pq.read_table(
        io.BytesIO(fs.cat_file(path)),
        columns=["TASK", "TASK_ID", "SOURCE", "HARNESS", "GRADER", "ENVIRONMENT", "ENVIRONMENT_FILES", "WORKDIR", "BACKEND"],
    )
    wanted = set(args.only)
    groups: dict[str, list[dict[str, Any]]] = {slug: [] for slug in wanted}
    for row in tbl.to_pylist():
        if row["BACKEND"] != "daytona:data":
            continue
        slug = (row["TASK_ID"] or "").split(":", 1)[0]
        if slug in groups and len(groups[slug]) < args.per_source:
            groups[slug].append(row)
    picked: dict[str, Any] = {}
    for slug, rows in groups.items():
        picked[slug] = rows or [{"TASK_ID": slug, "SOURCE": slug, "TASK": "", "HARNESS": "", "GRADER": "", "ENVIRONMENT": json.dumps({"type": "missing"}), "ENVIRONMENT_FILES": "", "WORKDIR": "", "BACKEND": ""}]

    overrides = json.loads(Path(args.image_overrides).read_text(encoding="utf-8")) if args.image_overrides else {}
    if overrides:
        for slug, rows in picked.items():
            if slug not in overrides:
                continue
            for row in rows:
                env = json.loads(row["ENVIRONMENT"] or "{}")
                env["image"] = overrides[slug]
                env["type"] = "image"
                row["ENVIRONMENT"] = json.dumps(env)
    factory = LocalMachineFactory(image_cache=CACHE)
    results: dict[str, Any] = {}
    for slug, rows in picked.items():
        traces = []
        for row in rows:
            log.info("[%s] LOCAL run of %s", slug, row["TASK_ID"])
            trace = await run_one(factory, row, oc, pi_tar, args.online)
            traces.append(trace)
            log.info("[%s] %s score=%s :: %s", slug, trace.get("status"), trace.get("score"), str(trace.get("cause"))[:140])
        scored = [t for t in traces if t.get("score") is not None]
        results[slug] = {
            "status": "ran OK" if traces and all(t.get("status") == "ran OK" for t in traces) else (traces[0].get("status") if traces else "none"),
            "scores": [t.get("score") for t in traces],
            "mean_score": (sum(t["score"] for t in scored) / len(scored)) if scored else None,
            "traces": traces,
        }

    fs_out, root = fsspec.core.url_to_fs(args.out)
    root = root.rstrip("/")
    fs_out.makedirs(root, exist_ok=True)
    with fs_out.open(f"{root}/local_traces.json", "wb") as fh:
        fh.write(json.dumps(results, indent=2).encode())
    print(json.dumps({k: {"status": v.get("status"), "scores": v.get("scores"), "mean": v.get("mean_score")} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
