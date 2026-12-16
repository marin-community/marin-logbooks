import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

MAIN = Path("/Users/benfeuer/Documents/marin")
STATE_PATH = Path("/Users/benfeuer/Documents/experiments/active/sftscale134-phase2-gap/scratch/phase2b-monitoring_state.json")
ARTIFACTS = STATE_PATH.parent / "phase2b-v3"
ARTIFACTS.mkdir(exist_ok=True)
BASE = ("uv", "run", "iris", "--cluster=marin")
TERMINAL = {"succeeded", "failed", "killed", "cancelled", "canceled", "stopped"}
STATS = ("n_completed_trials", "n_errored_trials", "n_running_trials", "n_pending_trials", "n_cancelled_trials", "n_retries")

def run(*command, env=None, cwd=MAIN, timeout=90):
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)

def save(state):
    staging_path = STATE_PATH.with_suffix(".pending")
    staging_path.write_text(json.dumps(state, indent=2) + "\n")
    staging_path.replace(STATE_PATH)

def sync_object(url, name, env):
    destination = ARTIFACTS / name
    pending = destination.with_suffix(".pending")
    result = run("uv", "run", "fsutil", "cp", url, str(pending), env=env)
    if result.returncode:
        return None
    data = json.loads(pending.read_text())
    pending.replace(destination)
    return data

def refresh_storage_credentials(existing):
    now = datetime.datetime.now(datetime.UTC)
    if existing and now < datetime.datetime.fromisoformat(existing["Expiration"].replace("Z", "+00:00")) - datetime.timedelta(minutes=45):
        return existing
    result = run(*BASE, "auth", "cw-s3-creds")
    if not result.returncode:
        return json.loads(result.stdout)
    if existing and now < datetime.datetime.fromisoformat(existing["Expiration"].replace("Z", "+00:00")):
        return existing
    return None

def read_archives(state, status, creds):
    if not creds:
        return "Regional S3 credential mint failed"
    with tempfile.TemporaryDirectory(prefix="phase2b-cw.") as private:
        profile = Path(private) / "credentials"
        lines = ["[coreweave]", "aws_access_key_id=" + creds["AccessKeyId"], "aws_secret_access_key=" + creds["SecretAccessKey"]]
        if session_token := creds.get("SessionToken"):
            lines.append("aws_session_token=" + session_token)
        profile.write_text("\n".join(lines) + "\n")
        env = dict(os.environ, AWS_SHARED_CREDENTIALS_FILE=str(profile), AWS_PROFILE="coreweave")
        stats = sync_object(state["result"], "harbor-result.json", env)
        if stats:
            state["harbor_updated_at"] = stats["updated_at"]
            state["harbor_finished_at"] = stats["finished_at"]
            state["harbor_stats"] = {key: stats["stats"].get(key, 0) for key in STATS}
        if not stats or stats["finished_at"] or status in TERMINAL:
            summary = sync_object(state["summary"], "summary.json", env)
            if not summary and status in TERMINAL and stats and stats["finished_at"]:
                worktree = Path(state["worktree"])
                lane = worktree / "logbooks/134-snowball-sft-scaling"
                seal = run(
                    "uv", "run", "--no-sync", "python", str(STATE_PATH.parent / "phase2b-seal-completed-archive.py"),
                    state["output"], state["result"], state["summary"],
                    env=dict(env, PYTHONPATH=os.pathsep.join(map(str, (worktree, lane)))),
                    cwd=worktree, timeout=420,
                )
                if seal.returncode:
                    return "Iris finished without a usable automatic score seal; independent seal failed"
                summary = sync_object(state["summary"], "summary.json", env)
                if not summary:
                    return "Independent score seal is not yet readable"
            if summary:
                if not sync_object(state["lock"], "lock.json", env):
                    return "Harbor lock archive read failed"
                state["local_summary"] = str(ARTIFACTS / "summary.json")
                state["scores"] = {key: summary[key] for key in ("assigned", "reward_available", "pass@1", "pass@8", "errors", "verified_wins_by_error")}
        if not stats:
            return "Harbor result archive read failed"
    return None

def verify_archive(state):
    pins = Path(state["worktree"]) / "logbooks/134-snowball-sft-scaling/task-pins.json"
    previous = STATE_PATH.parent / "phase2b-phase2-base-seal.json"
    result = run(sys.executable, str(STATE_PATH.parent / "phase2b-verify.py"), str(ARTIFACTS), str(pins), str(previous))
    if result.returncode:
        state["seal_verification"] = "failed independent verification"
        save(state)
        print("Seal failed independent verification", flush=True)
        return
    diagnostics_path = ARTIFACTS / "comparison.json"
    diagnostics_path.write_text(result.stdout)
    state["seal_verification"] = str(diagnostics_path)
    save(state)
    print("Verified all 800 assignments and saved comparison", flush=True)


def main():
    state = json.loads(STATE_PATH.read_text())
    delay = 30
    previous = None
    credentials = None
    while True:
        status = None
        failures = []
        try:
            result = run(*BASE, "job", "describe", state["job_id"])
            match = re.search(r"^State:\s+(\w+)", result.stdout, re.MULTILINE)
            if result.returncode or not match:
                failures.append("Iris status request failed")
            else:
                status = match.group(1).lower()
                state["iris_state"] = status
                state["iris_checked_at"] = datetime.datetime.now(datetime.UTC).isoformat()
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
            failures.append("Iris status read failed (" + type(exc).__name__ + ")")
        try:
            credentials = refresh_storage_credentials(credentials)
            blocker = read_archives(state, status, credentials)
            if blocker:
                failures.append(blocker)
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
            failures.append("Archive read failed (" + type(exc).__name__ + ")")
        if failures:
            state["monitor_blocker"] = ", ".join(failures)
        else:
            state.pop("monitor_blocker", None)
        if stats := state.get("harbor_stats"):
            terminal_trials = stats["n_completed_trials"]
            state["observation"] = f"Harbor recorded {terminal_trials}/800 outcomes as of {state['harbor_updated_at']}."
        save(state)
        snapshot = {key: state[key] for key in ("iris_state", "harbor_updated_at", "harbor_finished_at", "harbor_stats", "monitor_blocker", "scores") if key in state}
        if snapshot != previous:
            print(datetime.datetime.now(datetime.UTC).isoformat(), json.dumps(snapshot), flush=True)
            previous = snapshot
        if state.get("scores") and "seal_verification" not in state:
            verify_archive(state)
        if state.get("monitor_blocker"):
            time.sleep(delay)
            delay = min(240, delay * 2)
        elif status in TERMINAL:
            break
        else:
            delay = 30
            time.sleep(120)

if __name__ == "__main__":
    main()
