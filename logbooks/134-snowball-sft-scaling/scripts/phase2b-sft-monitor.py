"""Track and resume the registered Phase 2b SFT stages from their existing artifacts."""

import datetime as dt
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = Path("/Users/benfeuer/Documents/marin-worktrees/sftscale134-phase2b-logbook")
LANE = Path("logbooks/134-snowball-sft-scaling")
STATE = HERE / "phase2b-sft-state.json"
IRIS = ("uv", "run", "iris", "--cluster=marin")
REGION = "s3://marin-rno2a/marin/experiments/sftscale134/phase2b-v1"
PROBE_OBJECT = (
    f"{REGION.removesuffix('/phase2b-v1')}/phase2-v1/base/generation_config.json"
)
EVAL_RESULTS = f"{REGION}/sftscale134-phase2b-sft-seed0-v1"
TRAIN_REVISION = "947663c4ff99660615e19688b83462a2fcf26b43"
EVAL_REVISION = "6b689ee568a3575c6a71d1dc4f16dd43f0aecf70"
JOBS = {
    "prepare": (
        "sftscale134-phase2b-prepare-v2",
        TRAIN_REVISION,
        ("phase2b-prepare", "v2"),
    ),
    "train": (
        "sftscale134-phase2b-train-seed0-v2",
        TRAIN_REVISION,
        ("phase2b-train", "v2", "0", "sftscale134-phase2b-prepare-v2"),
    ),
    "export": (
        "sftscale134-phase2b-export-seed0-v1",
        TRAIN_REVISION,
        ("phase2b-export", "v1", "0"),
    ),
    "eval": (
        "sftscale134-phase2b-eval-seed0-v1",
        EVAL_REVISION,
        ("phase2b-evaluate", "v1", "0", EVAL_REVISION),
    ),
}
FAILURE = {"failed", "killed", "cancelled", "canceled", "stopped"}
SUCCESS = {"succeeded", "success"}
INVALID_KEY = "InvalidAccessKeyId"
START_TIMES = {
    "prepare": "2026-12-16T14:41:44+00:00",
    "train": "2026-12-16T14:41:48+00:00",
}


def now():
    return dt.datetime.now(dt.UTC)


def run(*command, cwd=TREE, timeout=40, env=None):
    return subprocess.run(
        command,
        check=False,
        cwd=cwd,
        timeout=timeout,
        env=env,
        capture_output=True,
        text=True,
    )


def job_id(stage):
    return f"/benfeuer/{JOBS[stage][0]}"


def describe(stage):
    name = job_id(stage)
    result = run(*IRIS, "job", "describe", name)
    if result.returncode != 0:
        if f"Job {name} not found" in result.stderr:
            return "absent"
        raise RuntimeError("Iris status request failed")
    match = re.search(r"^State:\s+(\w+)", result.stdout, re.MULTILINE)
    if match is None:
        raise RuntimeError("Iris status response had no job state")
    return match[1].lower()


def submit(stage, record):
    _, revision, args = JOBS[stage]
    checkout = TREE
    if stage != "eval" and run("git", "rev-parse", "HEAD").stdout.strip() != revision:
        checkout = TREE.parent / f"sftscale134-phase2b-resume-{stage}"
        if not checkout.exists():
            result = run("git", "worktree", "add", "--detach", str(checkout), revision)
            if result.returncode:
                raise RuntimeError("The pinned retry worktree could not be created")
        pinned = run("git", "rev-parse", revision).stdout.strip()
        if run("git", "rev-parse", "HEAD", cwd=checkout).stdout.strip() != pinned:
            raise RuntimeError(
                "The retry worktree does not contain the pinned revision"
            )
    setup = (
        "set -e\nset +x\nset -a\n"
        "source /Users/benfeuer/Documents/secrets.env >/dev/null 2>&1\n"
        'set +a\nexec bash "$@"'
    )
    submitted_at = now().isoformat()
    result = run(
        "bash",
        "-c",
        setup,
        "phase2b",
        str(LANE / "launch.sh"),
        *args,
        cwd=checkout,
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError("Iris submission failed")
    record["submitted_at"] = submitted_at
    record.pop("restarting", None)
    record["state"] = "submitted"


def has_expired_key(stage, record):
    start = dt.datetime.fromisoformat(record["submitted_at"])
    if now() - start < dt.timedelta(hours=11) and record["state"] not in FAILURE:
        return False
    result = run(
        *IRIS,
        "job",
        "logs",
        "--tail",
        "--max-lines",
        "2",
        "--substring",
        INVALID_KEY,
        "--since-ms",
        str(int(start.timestamp() * 1000)),
        job_id(stage),
    )
    return not result.returncode and INVALID_KEY in result.stdout


def expired_eval_probe(record):
    start = dt.datetime.fromisoformat(record["submitted_at"])
    trials = record.get("trials")
    if not trials or now() - start < dt.timedelta(hours=11):
        return False
    updated = dt.datetime.fromisoformat(trials["updated_at"])
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=dt.UTC)
    if now() - updated < dt.timedelta(minutes=20):
        return False
    probe = (
        "import os, sys\n"
        "from rigging.filesystem.storage_path import StoragePath\n"
        "from rigging.filesystem.s3_compat import configure_coreweave_s3\n"
        "os.environ['CW_S3_ENDPOINT'] = 'https://cwobject.com'\n"
        "os.environ['AWS_ENDPOINT_URL'] = 'https://cwobject.com'\n"
        "configure_coreweave_s3()\n"
        "try:\n"
        "    StoragePath(sys.argv[1]).read_bytes()\n"
        "except Exception as exc:\n"
        "    error = str(exc)\n"
        "    expired = any(marker in error for marker in ('403', 'InvalidAccessKeyId', 'Forbidden'))\n"
        "    print('EXPIRED_KEY' if expired else type(exc).__name__)\n"
        "else:\n"
        "    print('REGIONAL_READ_OK')\n"
    )
    result = run(
        *IRIS,
        "task",
        "exec",
        f"{job_id('eval')}/0",
        "--timeout",
        "25",
        "--",
        "uv",
        "run",
        "--no-sync",
        "python",
        "-c",
        probe,
        PROBE_OBJECT,
    )
    return not result.returncode and "EXPIRED_KEY" in result.stdout


def refresh_creds(creds):
    if creds and dt.datetime.fromisoformat(creds["Expiration"]) > now() + dt.timedelta(
        minutes=30
    ):
        return creds
    result = run(*IRIS, "auth", "cw-s3-creds")
    if result.returncode:
        raise RuntimeError("Iris could not issue regional storage credentials")
    return json.loads(result.stdout)


def archive_value(url, filename, creds):
    with tempfile.TemporaryDirectory(prefix="phase2b-sft-profile-") as folder:
        profile = Path(folder) / "credentials"
        values = [
            "[coreweave]",
            f"aws_access_key_id={creds['AccessKeyId']}",
            f"aws_secret_access_key={creds['SecretAccessKey']}",
        ]
        if token := creds.get("SessionToken"):
            values.append(f"aws_session_token={token}")
        profile.write_text("\n".join(values) + "\n")
        profile.chmod(0o600)
        env = dict(
            os.environ,
            AWS_SHARED_CREDENTIALS_FILE=str(profile),
            AWS_PROFILE="coreweave",
        )
        temporary = Path(folder) / filename
        result = run("uv", "run", "fsutil", "cp", url, str(temporary), env=env)
        if result.returncode:
            return None
        value = json.loads(temporary.read_bytes())
        artifacts = HERE / "phase2b-sft"
        artifacts.mkdir(exist_ok=True)
        pending = artifacts / (filename + ".new")
        pending.write_bytes(temporary.read_bytes())
        pending.replace(artifacts / filename)
        return value


def watch_evaluation(record, creds):
    startup = archive_value(f"{EVAL_RESULTS}/startup.json", "startup.json", creds)
    if not startup:
        return False
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(TREE), str(TREE / LANE))))
    result = run(
        "uv",
        "run",
        "--no-sync",
        "python",
        str(HERE / "phase2b-sft-archive.py"),
        startup["output_dir"],
        env=env,
    )
    if result.returncode == 0:
        stats = json.loads(result.stdout)
        record["trials"] = stats
    archive_finished = record.get("trials", {}).get("finished_at")
    if record["state"] in SUCCESS or (record["state"] in FAILURE and archive_finished):
        comparison = archive_value(
            f"{EVAL_RESULTS}/comparison.json", "comparison.json", creds
        )
        summary = archive_value(f"{EVAL_RESULTS}/summary.json", "summary.json", creds)
        if (
            comparison
            and summary
            and summary.get("assigned") == 800
            and comparison.get("tasks") == 100
        ):
            record["metrics"] = comparison["metrics"]
            return True
        if record["state"] in FAILURE:
            seal = run(
                "uv",
                "run",
                "--no-sync",
                "python",
                str(HERE / "phase2b-sft-archive.py"),
                startup["output_dir"],
                "--seal",
                env=env,
                timeout=600,
            )
            if seal.returncode:
                raise RuntimeError("The independent SFT score seal is unavailable")
    return False


def recover(stage, record):
    if not record.get("restarting"):
        record["restarting"] = True
        record["recoveries"] = record.get("recoveries", 0) + 1
        save_current()
    if record["state"] not in FAILURE | {"absent"}:
        name = job_id(stage)
        result = run(
            "iris-cancel-own",
            "--cluster",
            "marin",
            name,
            env=dict(os.environ, IRIS_AGENT_PREFIX=name),
        )
        if result.returncode:
            raise RuntimeError("Iris could not cancel the expired attempt")
        return
    submit(stage, record)


def save_current():
    temporary = STATE.with_suffix(".new")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(STATE)


def tick(creds):
    for stage, record in state["jobs"].items():
        status = describe(stage)
        record["state"] = status
        if record.get("restarting"):
            recover(stage, record)
            continue
        if status in SUCCESS:
            continue
        if "submitted_at" in record and has_expired_key(stage, record):
            recover(stage, record)
            continue
        if (
            stage == "train"
            and status in FAILURE
            and state["jobs"]["prepare"].get("recoveries")
            and state["jobs"]["prepare"]["state"] in SUCCESS
            and not record.get("dependency_recovery")
        ):
            submit(stage, record)
            record["dependency_recovery"] = True
            continue
        if (
            stage == "export"
            and status == "absent"
            and state["jobs"]["train"]["state"] in SUCCESS
        ):
            submit(stage, record)
        if (
            stage == "eval"
            and status == "absent"
            and state["jobs"]["export"]["state"] in SUCCESS
        ):
            submit(stage, record)
    evaluation = state["jobs"]["eval"]
    if evaluation["state"] not in {"absent", "submitted"}:
        creds = refresh_creds(creds)
        if watch_evaluation(evaluation, creds):
            state["complete"] = True
        elif (
            evaluation["state"] == "running"
            and not evaluation.get("restarting")
            and expired_eval_probe(evaluation)
        ):
            recover("eval", evaluation)
    state["checked_at"] = now().isoformat()
    return creds


if __name__ == "__main__":
    state = (
        json.loads(STATE.read_text())
        if STATE.exists()
        else {
            "jobs": {
                stage: {"submitted_at": START_TIMES[stage]}
                if stage in START_TIMES
                else {}
                for stage in JOBS
            }
        }
    )
    creds = None
    delay = 15
    last = None
    while not state.get("complete"):
        try:
            creds = tick(creds)
            state.pop("error", None)
            delay = 60
        except (
            RuntimeError,
            subprocess.TimeoutExpired,
            OSError,
            ValueError,
            KeyError,
        ) as exc:
            state["error"] = (
                str(exc) if type(exc) is RuntimeError else type(exc).__name__
            )
            delay = min(60, delay * 2)
        save_current()
        snapshot = (state.get("error"), state["jobs"])
        serialized = json.dumps(snapshot)
        if serialized != last:
            print(now().isoformat(), serialized, flush=True)
            last = serialized
        if not state.get("complete"):
            time.sleep(delay)
