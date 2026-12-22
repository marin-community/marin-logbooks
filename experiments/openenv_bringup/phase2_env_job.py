# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one Phase 2 environment sweep inside an Iris task.

The task builds an isolated environment for the bundled OpenEnv source, starts
the environment server (one per GPU for kernrl), drives episodes with the
already-tested rollout client, writes parquet shards, and uploads each shard
and a per-environment manifest to the private Hugging Face dataset.

Every worker is a separate `run_env` process with its own OpenEnv client, so
episodes run concurrently against one server and one model endpoint.
"""

import argparse
import asyncio
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from rigging.secrets import require_secret

WORKSPACE = Path(__file__).resolve().parents[2]
BUNDLE = WORKSPACE / "openenv_job_bundle"
VENV = Path("/tmp/phase2-venv")
OPENENV_PIN = "5aa41a884fae11344a83667fc8c3bd1284f595b1"

ENV_MODULES = {
    "data_analysis_env": "data_analysis_env.server.app:app",
    "finqa_env": "finqa_env.server.app:app",
    "ortools_env": "ortools_env.server.app:app",
    "sql_optim_env": "sql_optim_env.server.app:app",
    "agent_world_model_env": "agent_world_model_env.server.app:app",
    "calendar_env": "server.app:app",
    "kernrl": "kernrl.server.app:app",
}


def _run(command: list[str], **kwargs) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)


def _install(env: str) -> None:
    python = str(VENV / "bin" / "python")
    if not VENV.exists():
        _run(["uv", "venv", str(VENV), "--python", "3.12"])
    common = [
        "openai>=2",
        "pyarrow",
        "huggingface-hub",
        "fastapi",
        "uvicorn[standard]",
        "websockets>=15",
        "pydantic>=2",
        "requests",
        "fastmcp>=4",
        "httpx",
        "httpx-sse",
    ]
    if env == "kernrl":
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                "--torch-backend",
                "cu128",
                "torch",
                "triton",
                "numpy",
                *common,
            ]
        )
        _run(["uv", "pip", "install", "--python", python, "--no-deps", "-e", str(BUNDLE / "openenv"), "-e", str(BUNDLE / "kernrl")])
        return
    if env == "agent_world_model_env":
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                "openai>=2",
                "pyarrow",
                "huggingface-hub",
                "fastapi",
                "uvicorn[standard]",
                "websockets>=15",
                "pydantic>=2",
                "requests",
                "httpx",
                "httpx-sse",
            ]
        )
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                python,
                "--prerelease=allow",
                "-e",
                str(BUNDLE / "openenv"),
                "-e",
                str(BUNDLE / "envs" / env),
            ]
        )
        return
    extra = {
        "data_analysis_env": ["pandas", "numpy", "openpyxl", "scikit-learn", "math-verify[antlr4_13_2]"],
        "finqa_env": ["pandas"],
        "ortools_env": ["ortools", "numpy", "scipy"],
        "sql_optim_env": ["duckdb"],
        "agent_world_model_env": [
            "gradio>=6.15.0",
            "mcp-agent==0.2.6",
            "fastapi-mcp==0.4.0",
            "sqlalchemy",
            "mcp==2.3.0",
        ],
        "calendar_env": [
            "sqlalchemy",
            "python-dateutil",
            "jsonschema",
            "httpx",
            "mcp",
            "langchain",
            "langchain-core",
            "langchain-openai",
            "langchain-anthropic",
            "langchain-google-genai",
            "python-dotenv",
        ],
    }[env]
    _run(["uv", "pip", "install", "--python", python, *common, *extra])
    target = BUNDLE / "envs" / env
    if (target / "pyproject.toml").exists():
        _run(["uv", "pip", "install", "--python", python, "--no-deps", "-e", str(BUNDLE / "openenv"), "-e", str(target)])
    else:
        _run(["uv", "pip", "install", "--python", python, "--no-deps", "-e", str(BUNDLE / "openenv")])


def _wait_health(port: int, timeout: float = 1800.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(2)
    raise TimeoutError(f"server on {port} did not become healthy")


def _prepare_data(env: str, work: Path) -> dict[str, str]:
    if env == "finqa_env":
        from huggingface_hub import snapshot_download

        destination = work / "finqa-data"
        if not destination.exists():
            snapshot_download(
                "snorkelai/finqa-data",
                repo_type="dataset",
                local_dir=str(destination),
                token=None,
            )
        return {"FINQA_DATA_PATH": str(destination)}
    if env == "agent_world_model_env":
        return {"AWM_DATA_DIR": str(work / "awm-data"), "OPENENV_AWM_READY_TIMEOUT": "600"}
    if env == "data_analysis_env":
        return {"DATA_ANALYSIS_TASKS_ROOT": str(work / "data-analysis-tasks")}
    return {}


def _start_server(env: str, port: int, work: Path, extra_env: dict[str, str], gpu: int | None) -> subprocess.Popen:
    venv_bin = VENV / "bin"
    log = (work / f"server-{port}.log").open("w")
    command = [str(venv_bin / "uvicorn"), ENV_MODULES[env]]
    if env == "calendar_env":
        command += ["--app-dir", str(BUNDLE / "envs" / "calendar_env")]
    command += ["--host", "127.0.0.1", "--port", str(port)]
    environment = os.environ.copy()
    environment.update(extra_env)
    if env == "calendar_env":
        environment["API_PORT"] = str(port)
    if gpu is not None:
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
    server_dir = work / f"server-{port}"
    server_dir.mkdir(parents=True, exist_ok=True)
    print("+", " ".join(command), flush=True)
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment, cwd=str(server_dir))


def _flatten(record: dict, *, model: str, revision: str, serving: str, env: str, index: int) -> dict:
    task = record.get("task") or {}
    state = record.get("state") or {}
    task_id = (
        task.get("task_id")
        or state.get("task_id")
        or task.get("problem_id")
        or task.get("scenario")
        or task.get("problem")
        or json.dumps(task, sort_keys=True)
    )
    if task.get("task_idx") is not None and task.get("scenario"):
        task_id = f"{task['scenario']}#{task['task_idx']}"
    events = record.get("events") or []
    assistants = [event["assistant"] for event in events if "assistant" in event]
    model_seconds = sum(assistant.get("completion_s") or 0.0 for assistant in assistants)
    completion_tokens = sum(assistant.get("completion_tokens") or 0 for assistant in assistants)
    reasoning_tokens = sum(assistant.get("reasoning_tokens") or 0 for assistant in assistants)
    env_seconds = sum(event.get("env_step_s") or 0.0 for event in events)
    return {
        "model": model,
        "model_revision": revision,
        "serving_config": serving,
        "env": env,
        "openenv_pin": OPENENV_PIN,
        "task_id": str(task_id),
        "seed": int(record.get("seed", task.get("seed", index)) or index),
        "episode_index": index,
        "messages": json.dumps(record.get("messages"), default=str),
        "events": json.dumps(events, default=str),
        "grader_output": json.dumps(
            {"state": state, "last_event": events[-1] if events else None}, default=str
        ),
        "score": float(record["reward"]) if isinstance(record.get("reward"), (int, float)) else None,
        "elapsed_s": float(record.get("elapsed_s") or 0.0),
        "model_seconds": float(model_seconds),
        "completion_tokens": int(completion_tokens),
        "reasoning_tokens": int(reasoning_tokens),
        "env_seconds": float(env_seconds),
        "reset_seconds": float(record.get("reset_s") or 0.0),
        "turns": int(record.get("turns") or 0),
        "finish_reason": "done" if record.get("done") else "no_submission_or_max_turns",
        "created_at": datetime.now(UTC).isoformat(),
    }


def _upload_shard(
    api: HfApi,
    repo: str,
    prefix: str,
    manifest_name: str,
    rows: list[dict],
    shard_id: str,
    manifest: dict,
    env_dir: str | None = None,
) -> None:
    table = pa.Table.from_pylist(rows)
    env_dir = env_dir or manifest_name
    local = Path("/tmp/phase2") / f"{env_dir}-{shard_id}.parquet"
    local.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, local)
    path_in_repo = f"{prefix}/{env_dir}/part-{shard_id}.parquet"
    api.upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo, repo_id=repo, repo_type="dataset")
    scores = [row["score"] for row in rows if row["score"] is not None]
    manifest["shards"].append(
        {
            "path": path_in_repo,
            "episodes": len(rows),
            "mean_score": sum(scores) / len(scores) if scores else None,
            "completed_at": datetime.now(UTC).isoformat(),
        }
    )
    manifest["episodes"] = sum(shard["episodes"] for shard in manifest["shards"])
    manifest_path = Path("/tmp/phase2") / f"manifest-{manifest_name}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    api.upload_file(
        path_or_fileobj=str(manifest_path),
        path_in_repo=f"{prefix}/manifest-{manifest_name}.json",
        repo_id=repo,
        repo_type="dataset",
    )
    local.unlink()


def _drive_wave(
    args: argparse.Namespace,
    work: Path,
    env: str,
    servers: list[int],
    wave_start: int,
    wave_count: int,
    workers: int,
) -> list[dict]:
    python = str(VENV / "bin" / "python")
    base_urls = args.base_urls.split(",") if args.base_urls else [args.base_url]
    chunk = math.ceil(wave_count / workers)
    processes = []
    outputs = []
    for worker in range(workers):
        count = min(chunk, wave_count - worker * chunk)
        if count <= 0:
            break
        seed = wave_start + worker * chunk
        out = work / f"wave-{wave_start}-worker-{worker}.jsonl"
        log = (work / f"wave-{wave_start}-worker-{worker}.log").open("w")
        server_port = servers[worker % len(servers)]
        worker_base_url = base_urls[worker % len(base_urls)]
        command = [
            python,
            "-m",
            "experiments.openenv_bringup.run_env",
            env,
            "--base-url",
            worker_base_url,
            "--model",
            args.api_model,
            "--env-url",
            f"http://127.0.0.1:{server_port}",
            "--episodes",
            str(count),
            "--seed",
            str(seed),
            "--split",
            args.split,
            "--reasoning-effort",
            args.reasoning_effort,
            *(["--max-turns", str(args.max_turns)] if args.max_turns else []),
            "--max-tokens",
            str(args.max_tokens),
            *(["--fallback-base-urls", ",".join(base_urls)] if len(base_urls) > 1 else []),
            *(["--tool-mode", args.tool_mode] if getattr(args, "tool_mode", "server") != "server" else []),
            "--out",
            str(out),
        ]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(WORKSPACE)
        print("+", " ".join(command), flush=True)
        processes.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment), log))
        outputs.append(out)
    failures = []
    for process, log in processes:
        if process.wait() != 0:
            failures.append(process.returncode)
        log.close()
    if failures:
        print(f"WARNING: worker failures in wave {wave_start}: {failures}", flush=True)
        for worker in range(len(failures)):
            log_path = work / f"wave-{wave_start}-worker-{worker}.log"
            if log_path.exists():
                print(log_path.read_text()[-2000:], flush=True)
    records = []
    for output in outputs:
        if not output.exists():
            continue
        for line in output.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
        output.unlink()
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True, choices=sorted(ENV_MODULES))
    parser.add_argument("--model", required=True, help="repo@revision")
    parser.add_argument("--serving-config", required=True)
    parser.add_argument("--base-url", required=True, help="In-cluster OpenAI-compatible endpoint")
    parser.add_argument("--base-urls", default=None, help="Comma-separated endpoints distributed across workers")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--servers", type=int, default=1)
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument("--split", default="eval_verified")
    parser.add_argument("--reasoning-effort", default="max")
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--concurrency-per-gpu", type=int, default=1)
    parser.add_argument("--api-model", default="glm-5.3", help="Model name sent to the served endpoint")
    parser.add_argument("--hf-repo", default="open-athena/openenv-bringup-glm53-20261218")
    parser.add_argument("--tool-mode", default="server", choices=["server", "client"], help="Where Inkling tool calls are parsed")
    parser.add_argument("--hf-prefix", required=True, help="e.g. phase2/glm-5.3-flash")
    parser.add_argument("--manifest-name", default=None)
    args = parser.parse_args()
    env = args.env
    manifest_name = args.manifest_name or env
    model_repo, _, model_revision = args.model.partition("@")
    work = Path("/tmp/phase2") / env
    work.mkdir(parents=True, exist_ok=True)
    token = require_secret("HF_TOKEN")
    api = HfApi(token=token)
    _install(env)
    extra_env = _prepare_data(env, work)
    servers = [8300 + index for index in range(args.servers)]
    processes = [process for process in ()]
    process_handles = []
    for index, port in enumerate(servers):
        gpu = index if env == "kernrl" else None
        process = _start_server(env, port, work, extra_env, gpu)
        process_handles.append(process)
    try:
        for port in servers:
            _wait_health(port)
        try:
            existing = hf_hub_download(
                args.hf_repo,
                f"{args.hf_prefix}/manifest-{manifest_name}.json",
                repo_type="dataset",
                token=token,
            )
            manifest = json.loads(Path(existing).read_text())
            print(f"resuming manifest with {manifest.get('episodes')} episodes", flush=True)
        except Exception:
            manifest = {
                "model": args.model,
                "env": env,
                "openenv_pin": OPENENV_PIN,
                "serving_config": args.serving_config,
                "concurrency_per_gpu": args.concurrency_per_gpu,
                "step_lock": "per-gpu process lock" if env == "kernrl" else None,
                "max_tokens_per_turn": args.max_tokens,
                "max_turns": args.max_turns,
                "context_budget_tokens": args.max_tokens * (args.max_turns or 0),
                "shards": [],
                "episodes": 0,
            }
        remaining = args.episodes
        wave_start = args.start
        while remaining > 0:
            count = min(args.shard_size, remaining)
            records = _drive_wave(args, work, env, servers, wave_start, count, args.workers)
            rows = [
                _flatten(
                    record,
                    model=model_repo,
                    revision=model_revision,
                    serving=args.serving_config,
                    env=env,
                    index=wave_start + offset,
                )
                for offset, record in enumerate(records)
            ]
            for row in rows:
                row["concurrency_per_gpu"] = args.concurrency_per_gpu
                row["max_tokens_per_turn"] = args.max_tokens
                row["max_turns"] = args.max_turns
                row["context_budget_tokens"] = args.max_tokens * (args.max_turns or 0)
            _upload_shard(
                api,
                args.hf_repo,
                args.hf_prefix,
                manifest_name,
                rows,
                f"{wave_start:05d}-{count:05d}",
                manifest,
                env_dir=env,
            )
            print(json.dumps({"env": env, "uploaded": len(rows), "wave_start": wave_start}), flush=True)
            remaining -= count
            wave_start += count
    finally:
        for process in process_handles:
            process.terminate()
        for process in process_handles:
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    sys.exit(main())
