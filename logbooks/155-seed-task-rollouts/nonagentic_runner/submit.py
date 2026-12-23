"""Submit one long-lived Iris job per slot: each works a teacher replica's queue of non-agentic chat shards.

Each slot job runs from the ``benfeuer/seed-chat-fix`` (#13810) worktree and invokes the standard
``python -m marin.rollouts.shards`` entrypoint per shard with Together GLM-5.3-Flash judging
(``secret/tasks/users/me/evals``). West-01a slots go out at BATCH priority on preemptible capacity;
rno2a and 02a slots go out interactive, never production.

    uv run python submit.py --out-root s3://.../nonagentic_chat
"""

import argparse
import json
import subprocess
from pathlib import Path

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp, preemptible_constraint
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2
from marin.evaluation.task_worker import execution_config, worker_setup_script
from marin.rollouts.evaluation import EvaluationRunConfig
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import SecretBehavior

MARIN_REPO = Path("/Users/benfeuer/Documents/marin-worktrees/seed-chat-fix")
LANE_DIR = Path("/Users/benfeuer/Documents/experiments/active/seed-rollouts/nonagentic-runner")
WEST = "cw-us-west-01a"
JUDGE_ENDPOINT_URL = "https://api.together.xyz/v1"
JUDGE_MODEL = "zai-org/GLM-5.3-Flash"
EVALS_SECRET_REF = "secret/tasks/users/me/evals"

CPU = 8
MEMORY = "24g"
DISK = "64g"
MAX_FAILURE_RETRIES = 3
MAX_PREEMPTION_RETRIES = 1000

SLOT_WORKER_SCRIPT = r"""
import json
import logging
import os
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import UTC, datetime

import pyarrow.parquet as pq
from iris.client.client import iris_ctx
from marin.rollouts import shards
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import require_secret

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("seed-rollout-chat")

ENDPOINT_WAIT_SECONDS = 3600
ENDPOINT_POLL_SECONDS = 20
FAST_FAILURE_LIMIT = 3
FAST_FAILURE_SECONDS = 120
RETRY_EVERY_SHARDS = 10


def read_json(path: str) -> dict:
    return json.loads(StoragePath(path).read_text())


def write_json(path: str, document: dict) -> None:
    StoragePath(path).write_text(json.dumps(document, indent=1) + "\n")


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_endpoint(name: str, wait_seconds: float) -> str:
    client = iris_ctx().client
    deadline = time.monotonic() + wait_seconds
    while True:
        instances = client.list_endpoint_instances(name)
        if instances:
            raw = instances[0].address.rstrip("/")
            base = raw if raw.startswith("http") else f"http://{raw}"
            try:
                with urllib.request.urlopen(f"{base}/v1/models", timeout=10) as resp:
                    if resp.status == 200:
                        return f"{base}/v1"
            except Exception as exc:
                logger.info("endpoint %s -> %s not ready yet: %s", name, base, exc)
        if time.monotonic() > deadline:
            raise TimeoutError(f"Endpoint {name} did not become ready within {wait_seconds:.0f} s")
        time.sleep(ENDPOINT_POLL_SECONDS)


def shard_progress(shard: shards.ShardRow, rollout_parquet: str) -> tuple[int, int]:
    written = shards.written_task_keys(rollout_parquet)
    done = sum(1 for key in shard.task_keys if key in written)
    return done, len(shard.task_keys) - done


def shard_totals(shard: shards.ShardRow, *, archive_root: str, rollout_parquet: str) -> dict[str, int]:
    evidence = StoragePath(shards.evidence_path(archive_root, shard))
    target = evidence if evidence.exists() else StoragePath(rollout_parquet)
    if not target.exists():
        return {"attempts": 0, "failures": 0, "length_stops": 0, "prompt_tokens": 0, "completion_tokens": 0}
    with target.open("rb") as stream:
        table = pq.read_table(stream, columns=["outcome", "prompt_tokens", "completion_tokens", "stop_reason"])
    outcomes = table.column("outcome").to_pylist()
    return {
        "attempts": table.num_rows,
        "failures": sum(1 for outcome in outcomes if outcome in shards.RETRYABLE_OUTCOMES),
        "length_stops": sum(1 for reason in table.column("stop_reason").to_pylist() if reason == "length"),
        "prompt_tokens": sum(value or 0 for value in table.column("prompt_tokens").to_pylist()),
        "completion_tokens": sum(value or 0 for value in table.column("completion_tokens").to_pylist()),
    }


def evidence_objects(archive_root: str, shard: shards.ShardRow) -> int | None:
    directory = StoragePath(f"{archive_root}/{shard.shard_id}")
    return len(directory.ls()) if directory.exists() else None


def main() -> None:
    params = json.loads(sys.argv[1])
    slot = params["slot"]
    queue_path = params["queue"]
    manifest = params["manifest"]
    corpus_root = params["corpus_root"]
    archive_root = params["archive_root"]
    rollout_root = params["rollout_root"]
    state_root = params["state_root"]
    revision = params["revision"]
    handoff = params["handoff"]
    judge_endpoint = params["judge_endpoint"]
    judge_model = params["judge_model"]

    configure_coreweave_s3()
    job_id = str(iris_ctx().job_id)
    slot_queue = read_json(queue_path)
    rows = {row.shard_id: row for row in shards.read_shard_manifest(manifest)}
    shard_state_root = str(StoragePath(state_root) / slot)
    judge_api_key = require_secret("TOGETHER_API_KEY")

    logger.info(
        "slot %s: teacher %s, %d shards, region %s, endpoint %s, root %s, rev %s",
        slot,
        slot_queue["teacher"],
        len(slot_queue["shards"]),
        slot_queue["region"],
        slot_queue["endpoint"],
        job_id,
        revision[:12],
    )

    def work(entry: dict, sweep: int) -> bool:
        shard_id = entry["shard_id"]
        shard = rows[shard_id]
        state_path = str(StoragePath(shard_state_root) / f"{shard_id}.json")
        previous = read_json(state_path) if StoragePath(state_path).exists() else {}
        document = {
            "shard_id": shard_id,
            "slot": slot,
            "teacher": shard.teacher,
            "region": slot_queue["region"],
            "root": job_id,
            "pass": entry["pass"],
            "n_tasks": entry["n_tasks"],
            "endpoint": slot_queue["endpoint"],
            "config": slot_queue["config"],
            "attempts": previous.get("attempts", 0) + 1,
            "first_started_at": previous.get("first_started_at", utc_now()),
            "sweep": sweep,
            "updated_at": utc_now(),
        }
        rollout_parquet = str(StoragePath(rollout_root) / f"{shard_id}.parquet")
        done, pending = shard_progress(shard, rollout_parquet)
        if pending == 0:
            write_json(
                state_path,
                {
                    **document,
                    "state": "complete",
                    "rows_written": done,
                    "pending": 0,
                    "wall_seconds": previous.get("wall_seconds"),
                    **shard_totals(shard, archive_root=archive_root, rollout_parquet=rollout_parquet),
                    "evidence_objects": evidence_objects(archive_root, shard),
                },
            )
            return True

        write_json(state_path, {**document, "state": "running", "rows_written": done, "pending": pending})
        started = time.monotonic()
        try:
            endpoint = resolve_endpoint(slot_queue["endpoint"], ENDPOINT_WAIT_SECONDS)
            env = dict(os.environ)
            env["EVALUATION_SOLVER_ENDPOINT"] = endpoint
            env["EVALUATION_SOLVER_API_KEY"] = "not-required"
            env["EVALUATION_JUDGE_ENDPOINT"] = judge_endpoint
            env["EVALUATION_JUDGE_API_KEY"] = judge_api_key
            env["VERIFYIT_JUDGE_MODEL"] = judge_model
            cmd = [
                sys.executable,
                "-m",
                "marin.rollouts.shards",
                "--shard",
                shard_id,
                "--manifest",
                manifest,
                "--corpus-root",
                corpus_root,
                "--archive-root",
                archive_root,
                "--rollout-parquet",
                rollout_parquet,
                "--config",
                slot_queue["config"],
            ]
            subprocess.run(cmd, env=env, check=True)
        except Exception as error:
            logger.warning("shard %s failed: %s", shard_id, traceback.format_exc(limit=3))
            done, pending = shard_progress(shard, rollout_parquet)
            write_json(
                state_path,
                {
                    **document,
                    "state": "failed",
                    "rows_written": done,
                    "pending": pending,
                    **shard_totals(shard, archive_root=archive_root, rollout_parquet=rollout_parquet),
                    "error": f"{type(error).__name__}: {error}",
                    "wall_seconds": round(time.monotonic() - started, 1),
                },
            )
            return False

        done, pending = shard_progress(shard, rollout_parquet)
        totals = shard_totals(shard, archive_root=archive_root, rollout_parquet=rollout_parquet)
        write_json(
            state_path,
            {
                **document,
                "state": "complete" if pending == 0 else "partial",
                "rows_written": done,
                "pending": pending,
                **totals,
                "evidence_objects": evidence_objects(archive_root, shard),
                "wall_seconds": round(time.monotonic() - started, 1),
            },
        )
        logger.info(
            "shard %s sweep %d: %d written, %d pending, %d retryable attempts, %d completion tokens, %.0f s",
            shard_id,
            sweep,
            done,
            pending,
            totals["failures"],
            totals["completion_tokens"],
            time.monotonic() - started,
        )
        return pending == 0

    def handed_off() -> bool:
        if not StoragePath(handoff).exists():
            return False
        wanted = read_json(handoff).get("revision")
        if wanted and wanted != revision:
            logger.info("slot %s: handing off to revision %s at shard boundary (running %s)", slot, wanted, revision)
            return True
        return False

    fast_failures = 0
    incomplete: dict[str, dict] = {}
    for index, entry in enumerate(slot_queue["shards"], start=1):
        if handed_off():
            return
        done = work(entry, 1)
        seconds = read_json(str(StoragePath(shard_state_root) / f"{entry['shard_id']}.json")).get("wall_seconds") or 0
        fast_failures = 0 if done else fast_failures + (1 if seconds < FAST_FAILURE_SECONDS else 0)
        if done:
            incomplete.pop(entry["shard_id"], None)
        else:
            incomplete[entry["shard_id"]] = entry
        if fast_failures >= FAST_FAILURE_LIMIT:
            logger.error(
                "slot %s: %d shards failed in a row in under %d s; stopping the queue.",
                slot,
                fast_failures,
                FAST_FAILURE_SECONDS,
            )
            return
        if index % RETRY_EVERY_SHARDS == 0:
            for shard_id, retry in list(incomplete.items()):
                if work(retry, 2):
                    incomplete.pop(shard_id)
    for shard_id, entry in list(incomplete.items()):
        if work(entry, 3):
            incomplete.pop(shard_id)
    logger.info("slot %s: queue drained, %d shards need a requeue: %s", slot, len(incomplete), sorted(incomplete)[:20])


if __name__ == "__main__":
    main()
"""


def job_name(slot: str) -> str:
    return f"seedroll-chat-{slot}"


def marin_revision() -> str:
    """The commit this submission runs, which the worker compares with the handoff marker."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=MARIN_REPO, check=True, capture_output=True, text=True
    ).stdout.strip()


def submit_slot(client: IrisClient, slot: dict, out_root: str, manifest: str, revision: str) -> str:
    """Submit one slot's queue as a detached Iris job and return its root job id."""
    queue = f"{out_root}/queues/{slot['slot']}.json"
    config_path = f"{out_root}/configs/{slot['teacher']}.json"
    config = execution_config(EvaluationRunConfig.model_validate_json(StoragePath(config_path).read_text()))
    constraints = [Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value=slot["region"])]
    west = slot["region"] == WEST
    if west:
        constraints.append(preemptible_constraint(True, soft=True))
    payload = json.dumps(
        {
            "slot": slot["slot"],
            "queue": queue,
            "manifest": manifest,
            "corpus_root": f"{out_root}/corpora",
            "archive_root": f"{out_root}/archives",
            "rollout_root": f"{out_root}/rollouts",
            "state_root": f"{out_root}/state",
            "revision": revision,
            "handoff": f"{out_root}/handoff.json",
            "judge_endpoint": JUDGE_ENDPOINT_URL,
            "judge_model": JUDGE_MODEL,
        }
    )
    job = client.submit(
        entrypoint=Entrypoint.from_command("python3", "-c", SLOT_WORKER_SCRIPT, payload),
        name=job_name(slot["slot"]),
        resources=ResourceSpec(cpu=CPU, memory=MEMORY, disk=DISK),
        environment=EnvironmentSpec(
            setup_scripts=(worker_setup_script(config),),
            secret_behavior=SecretBehavior.ISOLATE,
            secret_refs=(EVALS_SECRET_REF,),
        ),
        constraints=constraints,
        max_retries_failure=MAX_FAILURE_RETRIES,
        max_retries_preemption=MAX_PREEMPTION_RETRIES,
        priority_band=job_pb2.PRIORITY_BAND_BATCH if west else job_pb2.PRIORITY_BAND_INTERACTIVE,
        egress_policy=job_pb2.EGRESS_POLICY_CLUSTER,
        tags=job_pb2.JobTags(category=JobCategory.EVALUATION),
    )
    return str(job.job_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=str(LANE_DIR / "placement.json"), help="Placement summary from placement.py.")
    parser.add_argument(
        "--out-root",
        default="s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222/nonagentic_chat",
        help="Lane root holding queues, configs and the manifest.",
    )
    parser.add_argument("--slots", nargs="*", help="Submit only these slot names.")
    parser.add_argument("--limit", type=int, help="Submit at most this many slots (a smoke test).")
    parser.add_argument("--roots", default=str(LANE_DIR / "roots.json"), help="Where to record the submitted roots.")
    parser.add_argument("--dry-run", action="store_true", help="Print the submissions without submitting them.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    plan = json.loads(Path(arguments.plan).read_text())
    slots = [slot for slot in plan["slots"] if not arguments.slots or slot["slot"] in arguments.slots]
    if arguments.limit is not None:
        slots = slots[: arguments.limit]
    if arguments.dry_run:
        for slot in slots:
            print(json.dumps({**slot, "job": job_name(slot["slot"])}, indent=1))
        return

    roots = json.loads(Path(arguments.roots).read_text()) if Path(arguments.roots).exists() else {}
    revision = marin_revision()
    with connect_controller(config_file=MARIN_REPO / "lib/iris/config/marin.yaml", cluster_name="marin") as endpoint:
        client = IrisClient.remote(endpoint.url, workspace=MARIN_REPO, credentials=endpoint.credentials)
        for slot in slots:
            if slot["slot"] in roots:
                print(f"{slot['slot']}: already submitted as {roots[slot['slot']]}")
                continue
            root = submit_slot(client, slot, arguments.out_root, plan["manifest"], revision)
            roots[slot["slot"]] = root
            Path(arguments.roots).write_text(json.dumps(roots, indent=1) + "\n")
            print(f"{slot['slot']}: {root}")


if __name__ == "__main__":
    main()
