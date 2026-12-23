"""Submit one long-lived Iris job per slot: each works a teacher replica's queue of non-agentic shards.

The placement step writes one queue per slot under the lane root. This launcher submits a job for every
slot in its own region, detached (``--no-wait`` semantics: ``IrisClient.submit`` returns immediately),
and records the roots next to the lane's ledger. West-01a slots go out at BATCH priority on preemptible
capacity; rno2a and 02a slots go out interactive, never production.

Run from the marin checkout that carries the shard driver, after ``placement.py``:

    uv run python <this file> --plan ../../../../experiments/.../placement.json

Nothing waits here: the slot jobs run for days. Monitor with ``ledger.py`` and ``iris job wait``.
"""

import argparse
import json
import subprocess
from pathlib import Path

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.secrets import SecretBehavior

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp, preemptible_constraint
from iris.cluster.types import Entrypoint, EnvironmentSpec, JobCategory, ResourceSpec
from iris.rpc import job_pb2

from experiments.seed_task_rollouts.nonagentic_worker import run_slot
from marin.evaluation.task_worker import execution_config, worker_setup_script
from marin.rollouts.evaluation import EvaluationRunConfig

MARIN_REPO = Path("/Users/benfeuer/Documents/marin-worktrees/nonagentic-runner")
LANE_DIR = Path("/Users/benfeuer/Documents/experiments/active/seed-rollouts/nonagentic-runner")
WEST = "cw-us-west-01a"

CPU = 8
MEMORY = "24g"
DISK = "64g"
MAX_FAILURE_RETRIES = 3
MAX_PREEMPTION_RETRIES = 1000


def job_name(slot: str) -> str:
    return f"seedroll-na-{slot}"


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
    job = client.submit(
        entrypoint=Entrypoint.from_callable(
            run_slot,
            slot=slot["slot"],
            queue=queue,
            manifest=manifest,
            corpus_root=f"{out_root}/corpora",
            archive_root=f"{out_root}/archives",
            rollout_root=f"{out_root}/rollouts",
            state_root=f"{out_root}/state",
            revision=revision,
            handoff=f"{out_root}/handoff.json",
        ),
        name=job_name(slot["slot"]),
        resources=ResourceSpec(cpu=CPU, memory=MEMORY, disk=DISK),
        environment=EnvironmentSpec(setup_scripts=(worker_setup_script(config),), secret_behavior=SecretBehavior.ISOLATE),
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
    parser.add_argument("--out-root", required=True, help="Lane root holding queues, configs and the manifest.")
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
