"""Submit registered pooled Phase 3 jobs only after their dependencies succeed."""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

WORKTREES = Path("/Users/benfeuer/Documents/marin-worktrees")
EXPORT_WORKTREE = WORKTREES / "sftscale134-export-13427"
EVAL_WORKTREE = WORKTREES / "sftscale134-pooled-evals"
IRIS = WORKTREES / "snowball-sft-scaling/.venv/bin/iris"
STATUS = Path(__file__).resolve().parents[1] / "STATUS.md"
LANE = "logbooks/134-snowball-sft-scaling"
PREFIX = "sftscale134-"
EXPORTER_SHA = "966b1baaf33c1ecd8c19e0949b9f318162c669d4"
EVAL_SHA = "5a369512fcc668661c3d8805786a8c969667669a"
TERMINAL_FAILURES = {"failed", "killed", "cancelled", "canceled"}
RESOURCES = [
    "--target-cluster", "cw-rno2a", "--priority", "batch", "--timeout", "0", "--no-wait",
    "--tracking-category", "evaluation", "--tracking-gh-issue",
    "https://github.com/marin-community/marin-logbooks/issues/134", "--enable-extra-resources",
    "--cpu", "4", "--memory", "8GB", "--disk", "16GB", "--extra", "cpu", "-e", "PYTHONPATH", ".",
]
HF = ["--secret", "HF_TOKEN", "secret:HF_READ_TOKEN"]


def note(message: str) -> None:
    line = f"- {datetime.now(UTC):%Y-%m-%d %H:%M:%S UTC}. {message}"
    with STATUS.open("a") as output:
        output.write("\n" + line + "\n")
    print(line, flush=True)


def call(*args: str, worktree: Path = EVAL_WORKTREE) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(IRIS), "--cluster", "marin", *args], cwd=worktree, text=True, capture_output=True)


def root(name: str) -> str:
    return f"/benfeuer/{PREFIX}{name}"


def submit(name: str, description: str, script: str, args: list[str], worktree: Path, secrets: list[str]) -> None:
    jobs = call("job", "list", "--prefix", root(name), "--limit", "12")
    jobs.check_returncode()
    for line in jobs.stdout.splitlines():
        words = line.split()
        if words and words[0] == root(name):
            if words[1] in TERMINAL_FAILURES:
                raise RuntimeError(f"Registered root {root(name)} already exited {words[1]}")
            print(f"Using existing {root(name)} ({words[1]})", flush=True)
            return
    run = call(
        "job", "run", *RESOURCES, *secrets, "--job-name", f"{PREFIX}{name}", "--description", description,
        "--", "python", f"{LANE}/{script}", *args, worktree=worktree,
    )
    if run.returncode:
        raise RuntimeError(f"Submission {root(name)} exited {run.returncode}: {run.stderr[-600:]}")
    note(f"Iris accepted `{root(name)}` at BATCH priority with no deadline.")


def wait_success(name: str) -> None:
    while True:
        result = call("job", "wait", root(name))
        lines = result.stdout.strip().splitlines()
        state = lines[-1].lower() if lines else ""
        if result.returncode == 0 and state == "succeeded":
            return
        if state in TERMINAL_FAILURES:
            raise RuntimeError(f"{root(name)} exited {state}.")
        print(f"Waiting on {root(name)} after a transient watcher error: {result.stderr.strip()[-300:]}", flush=True)
        time.sleep(60)


def receipt(name: str, key: str) -> dict:
    for _ in range(6):
        logs = call("job", "logs", root(name), "--substring", f'"{key}"', "--max-lines", "8")
        for line in reversed(logs.stdout.splitlines()):
            payload = line.partition(" | ")[2]
            if payload.startswith("{"):
                data = json.loads(payload)
                if key in data:
                    return data
        time.sleep(10)
    raise RuntimeError(f"Receipt missing from {root(name)}")


def verify_tree(worktree: Path, revision: str) -> None:
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=worktree, text=True).strip()
    if actual != revision:
        raise RuntimeError(f"Unexpected revision in {worktree}: {actual}")


def run(dose: str) -> None:
    verify_tree(EXPORT_WORKTREE, EXPORTER_SHA)
    verify_tree(EVAL_WORKTREE, EVAL_SHA)
    if (EXPORT_WORKTREE / LANE / "phase3_pooled_export.py").read_bytes() != (
        EVAL_WORKTREE / LANE / "phase3_pooled_export.py"
    ).read_bytes():
        raise RuntimeError("The packaged export launcher differs from the published launcher.")
    identity = f"pooled-n{dose}"
    export_name = f"phase3-eos-export-{identity}-v2"
    probe_name = f"phase3-probe-{identity}-eos-v1"
    if dose == "max":
        wait_success("phase3-train-pooled-nmax-v4")
        submit(export_name, "Export the permanent pooled max checkpoint with the pinned canonical CPU exporter",
               "phase3_pooled_export.py", [dose], EXPORT_WORKTREE, [])
        submit(probe_name, "Verify live EOS 128009 on the canonical pooled max export",
               "phase3_pooled_probe.py", [dose], EVAL_WORKTREE, HF)
    wait_success(export_name)
    export = receipt(export_name, "exporter_revision")
    if export["exporter_revision"] != EXPORTER_SHA or 128009 not in export["eos_token_id"]:
        raise RuntimeError(f"Unexpected canonical export receipt for {identity}")
    note(f"{identity} export committed as `{export['export_id']}` with exporter `{EXPORTER_SHA}` "
         f"and EOS `{export['eos_token_id']}`.")
    wait_success(probe_name)
    probe = receipt(probe_name, "stop_reason")
    if (probe.get("finish_reason"), probe["stop_reason"], probe.get("identity")) != (
        "stop", 128009, export["export_id"]
    ):
        raise RuntimeError(f"Unexpected live EOS receipt for {identity}")
    note(f"{identity} returned `stop_reason=128009` on the live serving probe.")
    args = ["pooled", "--size", dose, "--eos-repaired"]
    submit(f"phase3-eval-{identity}-imo-eos-v3", "Evaluate the qualified canonical pooled export on IMO",
           "phase3_imo.py", args, EVAL_WORKTREE, HF)
    submit(f"phase3-eval-{identity}-health-v2", "Evaluate the qualified canonical pooled export on HealthBench",
           "phase3_health.py", args, EVAL_WORKTREE, HF)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dose", choices=("31623", "max"))
    dose = parser.parse_args().dose
    try:
        run(dose)
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        note(f"Pooled n{dose} continuation requires follow-up. {exc}")
        raise SystemExit(1) from None
