# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reproduce curriculum_easy grader failures in each task's pinned verifyit pytest environment.

QC lane for launch27 run abc4bd0253f4. Reads the affected task rows (task_spec JSON), builds the
pinned grader runtime from each grader's ``packages_lock``, stages the verifier resources exactly as
the production runtime does (``/tests/verifier.toml`` plus the tests tree), cleans ``/app``, and runs
the production entrypoint ``verifyit.grade.main`` once per submission directory.

Each row may carry a ``submissions`` list of directories staged into ``/app`` before grading; a row
without one grades the empty submission. Every verdict is appended to ``verdicts.jsonl`` and a
per-task summary is printed at the end.
"""

import base64
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3
from taskcompendium.models import TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.runtime.local import FILES_DIRECTORY, local_runtime
from taskcompendium.runtime.resources import resource_bytes
from verifyit.spec import render_spec

GRADER_ENTRYPOINT = "from verifyit.grade import main; raise SystemExit(main())"
# Production stages at the filesystem root; QC_SANDBOX_ROOT remaps every grader path under one
# directory for hosts whose root is not writable (local smoke tests).
SANDBOX_ROOT = os.environ.get("QC_SANDBOX_ROOT", "")
SPEC_PATH = f"{SANDBOX_ROOT}/tests/verifier.toml"
WORKSPACE = Path(f"{SANDBOX_ROOT}/app")
TESTS = Path(f"{SANDBOX_ROOT}/tests")


def stage_verifier(task: TaskSpec, tests: Path, overrides: dict) -> None:
    """Write the verifier spec and every verifier resource under ``tests``.

    ``overrides`` carries optional ``grader_parameters`` and ``test_files`` (path under /tests to
    base64 content), which the repair lane sets on repaired rows.
    """
    tests.mkdir(parents=True, exist_ok=True)
    grader = task.grader
    parameters = {**grader.parameters, **overrides.get("grader_parameters", {})}
    spec = verifyit_spec(
        VerifyitGrader(kind=grader.kind, mode=grader.mode, parameters=parameters, placement=grader.placement)
    )
    text = render_spec(spec)
    if SANDBOX_ROOT:
        # The spec declares absolute grader-root paths; remap them under the sandbox root.
        text = text.replace('"/tests/', f'"{SANDBOX_ROOT}/tests/')
    (tests / "verifier.toml").write_text(text)
    for resource in task.resources.verifier:
        content = resource_bytes(resource)
        (tests / resource.path).write_bytes(content)
    for name, encoded in overrides.get("test_files", {}).items():
        target = tests / name.removeprefix("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(encoded))


def stage_submission(submission: dict, workspace: Path) -> None:
    """Stage one candidate submission: ``files`` maps absolute workspace paths to base64 content."""
    workspace.mkdir(parents=True, exist_ok=True)
    for entry in workspace.iterdir():
        # The workspace can be a mount point, so clear its contents instead of removing it.
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    for path, encoded in submission.get("files", {}).items():
        target = workspace / path.removeprefix("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(base64.b64decode(encoded))


def run_grader(
    spec_path: Path, workspace: Path, logs_dir: Path, env: dict[str, str], python: str, timeout: float
) -> dict:
    """Run the production grader entrypoint once and read its verdict."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    result = subprocess.run(
        [python, "-c", GRADER_ENTRYPOINT, str(spec_path), "--workspace", str(workspace), "--logs-dir", str(logs_dir)],
        capture_output=True,
        text=True,
        timeout=timeout,
        env={**os.environ, **env},
    )
    verdict_path = logs_dir / "verdict.json"
    verdict = (
        json.loads(verdict_path.read_text()) if verdict_path.is_file() else {"reward": None, "status": "missing_verdict"}
    )
    return {
        "reward": verdict.get("reward"),
        "status": verdict.get("status"),
        "detail": verdict.get("detail"),
        "exit_code": result.returncode,
        "stderr_tail": (result.stderr or "")[-1500:],
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }


def grader_env_for_runtime(task: TaskSpec) -> tuple[str, bytes | None]:
    """The lock URL the driver builds the runtime from, and the embedded files.tar for docker-build rows.

    The pinned release grades through a docker_build verifier environment that embeds its lock;
    validation runs the same lock bytes through the lock-only runtime. Returns the lock URL (a
    ``file://`` temp path for embedded locks) and the embedded placed-files archive.
    """
    environment = task.grader.placement.environment
    if environment.packages_lock is not None:
        return environment.packages_lock, None
    build = environment.docker_build
    if build is None:
        raise ValueError(f"{task.id} has no packages_lock or docker_build")
    files = build["files"] if isinstance(build, dict) else build.files

    def member(entry: object, name: str):
        if isinstance(entry, dict):
            return next(file for file in files if file["path"] == name)
        return next(file for file in files if file.path == name)

    def content_of(entry) -> bytes:
        source = entry["source"] if isinstance(entry, dict) else entry.source
        encoded = source["content_base64"] if isinstance(source, dict) else source.content_base64
        return base64.b64decode(encoded)

    lock_entry = member(files, "requirements.lock")
    content = content_of(lock_entry)
    temporary = Path(tempfile.mkdtemp(prefix="qc-lock-")) / "requirements.lock"
    temporary.write_bytes(content)
    files_entry = next(
        (file for file in files if (file["path"] if isinstance(file, dict) else file.path) == "files.tar"), None
    )
    archive = content_of(files_entry) if files_entry is not None else None
    return str(temporary), archive


def main() -> None:
    configure_coreweave_s3()
    rows_path = Path(sys.argv[1])
    raw = gzip.decompress(rows_path.read_bytes()) if rows_path.suffix == ".gz" else rows_path.read_bytes()
    rows = [{"task": TaskSpec.model_validate(row["task_spec_json"]), **row} for row in json.loads(raw)]
    output_dir = Path(os.environ.get("IRIS_OUTPUT_DIR", "."))
    output_dir.mkdir(parents=True, exist_ok=True)

    runtimes = {}
    for row in rows:
        lock_url, files_archive = grader_env_for_runtime(row["task"])
        if lock_url not in runtimes:
            runtime = local_runtime(lock_url)
            runtime.ensure_built()
            if files_archive is not None:
                # A docker-build row embeds its placed files; stage them under the runtime root.
                from taskcompendium.runtime.local import extract_files

                files_dir = runtime.root / FILES_DIRECTORY
                shutil.rmtree(files_dir, ignore_errors=True)
                extract_files(files_archive, files_dir)
            # Place the environment's files where the grader's variables expect them.
            archive = runtime.root / FILES_DIRECTORY
            env = dict(runtime.env)
            for key, value in env.items():
                if value.startswith("/"):
                    env[key] = str(archive / value.removeprefix("/"))
            runtimes[lock_url] = (runtime, env)
    runtime, env = next(iter(runtimes.values()))
    pinned_python = str(
        next(runtime.bin_dir / name for name in ("python3", "python") if (runtime.bin_dir / name).exists())
    )
    env = {**env, "PATH": f"{runtime.bin_dir}:{os.environ.get('PATH', '')}"}

    records = []
    for row in rows:
        task = row["task"]
        submissions = row.get("submissions") or [{"name": "empty", "files": {}}]
        for submission in submissions:
            TESTS.mkdir(parents=True, exist_ok=True)
            for entry in TESTS.iterdir():
                # Stale tests-dir files (e.g. a previous task's conftest) poison later collections.
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            stage_verifier(task, TESTS, row.get("overrides", {}))
            stage_submission(submission, WORKSPACE)
            logs_dir = Path(tempfile.mkdtemp(prefix="qc-verdict-"))
            outcome = run_grader(SPEC_PATH, WORKSPACE, logs_dir, env, pinned_python, task.grader.parameters["timeout"])
            record = {
                "task_id": task.id,
                "submission": submission["name"],
                "grader_lock": lock_url,
                "runtime_identity": runtime.identity,
                "pinned_python": pinned_python,
                **outcome,
            }
            records.append(record)
            print(json.dumps({key: record[key] for key in ("task_id", "submission", "status", "reward")}), flush=True)
            shutil.rmtree(logs_dir, ignore_errors=True)

    verdicts = output_dir / "verdicts.jsonl"
    verdicts.write_text("".join(json.dumps(record) + "\n" for record in records))
    summary = {}
    for record in records:
        key = f"{record['task_id'][-12:]}:{record['submission']}"
        summary[key] = {
            "status": record["status"],
            "reward": record["reward"],
            "error": (record["detail"] or {}).get("error"),
        }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
