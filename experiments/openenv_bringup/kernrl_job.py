# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the kernrl OpenEnv rollouts on one GPU inside an Iris task.

The task builds an isolated venv for the pinned OpenEnv checkout bundled in
``.openenv_job``, starts the kernrl server on loopback, drives graded episodes
against the served chat model, and uploads the trajectories to S3 from the
cluster.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from rigging.filesystem.storage_path import StoragePath

WORKSPACE = Path(__file__).resolve().parents[2]
BUNDLE = WORKSPACE / "openenv_job_bundle"
VENV = Path("/tmp/kernrl-venv")
PORT = 8107


def _run(command: list[str], **kwargs) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True, **kwargs)


def _wait_health(url: str, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(2)
    raise TimeoutError(f"{url} did not become healthy")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True, help="In-cluster OpenAI-compatible endpoint")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-s3", required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/openenv-kernrl"))
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    if not VENV.exists():
        _run(["uv", "venv", str(VENV), "--python", "3.12"])
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(VENV / "bin" / "python"),
                # The task image exports UV_TORCH_BACKEND=cpu for Marin's CPU workers.
                "--torch-backend",
                "cu128",
                "torch",
                "triton",
                "numpy",
                "fastapi",
                "uvicorn[standard]",
                "fastmcp>=4",
                "openai>=2",
                "websockets>=15",
                "pydantic>=2.12",
                "requests",
            ]
        )
        _run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(VENV / "bin" / "python"),
                "--no-deps",
                "-e",
                str(BUNDLE / "openenv"),
                "-e",
                str(BUNDLE / "kernrl"),
            ]
        )

    python = str(VENV / "bin" / "python")
    server_log = (args.work_dir / "server.log").open("w")
    server = subprocess.Popen(
        [
            str(VENV / "bin" / "uvicorn"),
            "kernrl.server.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
        ],
        stdout=server_log,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
    )
    try:
        _wait_health(f"http://127.0.0.1:{PORT}/health", timeout=600)
        out_path = args.work_dir / "kernrl.jsonl"
        env = os.environ.copy()
        env["PYTHONPATH"] = str(WORKSPACE)
        _run(
            [
                python,
                "-m",
                "experiments.openenv_bringup.run_env",
                "kernrl",
                "--base-url",
                args.base_url,
                "--env-url",
                f"http://127.0.0.1:{PORT}",
                "--episodes",
                str(args.episodes),
                "--seed",
                str(args.seed),
                "--out",
                str(out_path),
            ],
            env=env,
        )
        (StoragePath(args.out_s3) / "kernrl.jsonl").upload_from(str(out_path))
        summary_path = out_path.with_suffix(".summary.json")
        (StoragePath(args.out_s3) / "kernrl.summary.json").upload_from(str(summary_path))
        print(json.dumps({"uploaded": str(StoragePath(args.out_s3))}), flush=True)
    finally:
        server.terminate()
        server.wait(timeout=60)
        server_log.close()


if __name__ == "__main__":
    sys.exit(main())
