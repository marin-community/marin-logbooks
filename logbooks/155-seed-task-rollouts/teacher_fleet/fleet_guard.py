# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep the teacher fleet alive: detect a dead root or a short replica set and resubmit it.

One ``iris job list`` call per pass answers every question, because root and replica jobs are all named
under ``/benfeuer/teacher``: a root whose state is not ``running`` is dead, and a brokered root whose
children are fewer than its instance count is short. A root must look wrong on
``FAILURES_TO_REPAIR`` consecutive passes before it is resubmitted, so a rolling restart or a preemption
during placement does not fight the guard.

A replica that is waiting for a GPU node is not a missing replica. Both CoreWeave clusters run at their
full quota, so a root submitted at its final instance count can sit with some children ``building``
(SchedulingGated on Kueue quota) for as long as another root holds those nodes. Counting only ``running``
children made the guard treat that expected state as a fault and try to resubmit a root that already
exists, which Iris refuses. ``waiting`` children therefore count toward the replica set and suppress the
repair; a child that failed or was killed does not.

This runs on the submitting machine, not in a cluster: it only reads job state from the hub and shells out
to ``serve_teacher.py`` with the exact flags that built the root. Endpoint HTTP health is the readiness
watcher's job, because endpoints answer only from inside their own cluster.

    uv run python fleet_guard.py            # one pass
    uv run python fleet_guard.py --dry-run  # report what it would repair
"""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

HUB = "marin"
JOB_PREFIX = "/benfeuer/teacher"
JOB_ROOT = "/benfeuer"
FAILURES_TO_REPAIR = 3
STATE_FILE = Path(__file__).with_name("fleet_guard_state.json")
SERVE = str(Path(__file__).with_name("serve_teacher.py"))
MODELS = "experiments/evaluation/serve/models"
HF_SECRET_REF = "secret/tasks/users/me/hf"
# Pinned, already-staged region-local copies (see stage_regional_weights.py).
KIMI_RNO2A_SNAPSHOT = (
    "s3://marin-rno2a/marin/users/benfeuer/models/seed155/Kimi-K3.1-Pro-REAP50/c584c8fbee992c928998ada12efc605a34d0927e"
)
RNO2A_CACHE = ("MARIN_TEMP_PREFIX=s3://marin-rno2a/marin",)
EAST02A_CACHE = ("MARIN_TEMP_PREFIX=s3://marin-us-east-02a/marin",)
LIST_LINE = re.compile(r"^(?P<job>/\S+)\s+(?P<state>\S+)\s+\S+")


@dataclass(frozen=True)
class Root:
    """One Iris root that must exist for the fleet to be whole."""

    name: str
    model_config: str
    cluster: str
    instances: int = 1
    max_in_flight: int | None = None
    priority: str = "interactive"
    preemptible: bool = False
    description: str = ""
    # A root restarted onto the image-enabled configs had to take a new job name while the old root
    # still held the production one (Iris refuses a duplicate running name), so it keeps serving the
    # pre-cutover endpoint name from a new root name.
    endpoint: str | None = None
    # A replica can read the same pinned snapshot from a region-local copy instead of the shared
    # us-east-08a serving cache: either an explicit object-store snapshot, or the cluster's own
    # bucket via MARIN_TEMP_PREFIX.
    model_location: str | None = None
    worker_env: tuple[str, ...] = ()

    @property
    def endpoint_name(self) -> str:
        """Production endpoint this root serves."""
        return self.endpoint or self.name

    def serve_args(self) -> list[str]:
        args = [
            "uv",
            "run",
            "python",
            SERVE,
            "--model-config",
            f"{MODELS}/{self.model_config}",
            "--target-cluster",
            self.cluster,
            "--endpoint-name",
            f"/serve/{self.endpoint_name}",
            "--instances",
            str(self.instances),
            "--priority",
            self.priority,
            "--secret-ref",
            HF_SECRET_REF,
            "--description",
            self.description or f"teacher-fleet: {self.name} (fleet guard resubmit)",
        ]
        if self.endpoint is not None:
            args += ["--job-name", self.name]
        if self.model_location is not None:
            args += ["--model-location", self.model_location]
        for pair in self.worker_env:
            args += ["--worker-env", pair]
        if self.preemptible:
            args.append("--preemptible")
        if self.max_in_flight is not None:
            # Long generations outlive the library's 180 s worker and 240 s lease; the reply cap ends a reply.
            args += [
                "--max-in-flight",
                str(self.max_in_flight),
                "--worker-request-timeout",
                "1800",
                "--lease-timeout",
                "2700",
                "--proxy-request-timeout",
                "7200",
            ]
        return args


FLEET: tuple[Root, ...] = (
    Root(
        name="teacher-deepseek-mm",
        endpoint="teacher-deepseek",
        model_config="deepseek-ai/DeepSeek-V4.1-Flash-1214.yaml",
        cluster="cw-rno2a",
        instances=2,
        max_in_flight=16,
        description="teacher-fleet: DeepSeek home, 2 image-enabled replicas on rno2a (guarded)",
    ),
    Root(
        name="teacher-ergo",
        model_config="Amazon-FMR/Ergo.yaml",
        cluster="cw-rno2a",
        description="teacher-fleet: ergo home replica on rno2a (guarded)",
    ),
    Root(
        name="teacher-mistral-mm",
        endpoint="teacher-mistral",
        model_config="mistralai/NemoChonk-Flash-422B-A24B-Preview.yaml",
        cluster="cw-rno2a",
        instances=2,
        max_in_flight=16,
        description="teacher-fleet: Mistral home, 2 image-enabled replicas on rno2a (guarded)",
    ),
    *(
        Root(
            name=f"{endpoint}-mm",
            endpoint=endpoint,
            model_config=config,
            cluster="cw-us-east-02a",
            description=f"teacher-fleet: {endpoint.removeprefix('teacher-')} image-enabled home replica on 02a"
            " (guarded)",
        )
        for endpoint, config in (
            ("teacher-muse", "unsloth/Muse-Spark-Open-816B-A42B-NVFP4.yaml"),
            ("teacher-inkling", "thinkingmachines/Inkling-2-Small-H100.yaml"),
        )
    ),
    Root(
        name="teacher-glm",
        model_config="cyankiwi/GLM-5.3-AWQ-INT4.yaml",
        cluster="cw-us-west-01a",
        instances=10,
        max_in_flight=16,
        priority="batch",
        preemptible=True,
        description="teacher-fleet: GLM-5.3 AWQ, 10 instances on west-01a (guarded)",
    ),
    Root(
        name="teacher-hy4-mm",
        endpoint="teacher-hy4",
        model_config="RedHatAI/Hy4-NVFP4.yaml",
        cluster="cw-us-west-01a",
        instances=10,
        max_in_flight=16,
        priority="batch",
        preemptible=True,
        description="teacher-fleet: Hy4 NVFP4, 10 image-enabled instances on west-01a (guarded)",
    ),
    Root(
        name="teacher-inkling-west-mm",
        endpoint="teacher-inkling-west",
        model_config="thinkingmachines/Inkling-2-Small-H100.yaml",
        cluster="cw-us-west-01a",
        instances=4,
        max_in_flight=64,
        priority="batch",
        preemptible=True,
        description="teacher-fleet: Inkling off-home, 4 image-enabled instances on west-01a (guarded)",
    ),
    Root(
        name="teacher-mistral-west-mm",
        endpoint="teacher-mistral-west",
        model_config="mistralai/NemoChonk-Flash-422B-A24B-Preview.yaml",
        cluster="cw-us-west-01a",
        instances=2,
        max_in_flight=64,
        priority="batch",
        preemptible=True,
        description="teacher-fleet: Mistral off-home, 2 image-enabled instances on west-01a (guarded)",
    ),
    Root(
        name="teacher-deepseek-west-mm",
        endpoint="teacher-deepseek-west",
        model_config="deepseek-ai/DeepSeek-V4.1-Flash-1214.yaml",
        cluster="cw-us-west-01a",
        priority="batch",
        preemptible=True,
        description="teacher-fleet: DeepSeek off-home, 1 image-enabled instance on west-01a (guarded)",
    ),
    *(
        Root(
            name=f"teacher-muse-w{index}-mm",
            endpoint=f"teacher-muse-w{index}",
            model_config="unsloth/Muse-Spark-Open-816B-A42B-NVFP4.yaml",
            cluster="cw-us-west-01a",
            priority="batch",
            preemptible=True,
            description=f"teacher-fleet: Muse off-home replica {index}, image-enabled, on west-01a (guarded)",
        )
        for index in (1, 2, 3)
    ),
    *(
        Root(
            name=f"teacher-ergo-w{index}",
            model_config="Amazon-FMR/Ergo.yaml",
            cluster="cw-us-west-01a",
            priority="batch",
            preemptible=True,
            description=f"teacher-fleet: Ergo off-home replica {index} on west-01a (guarded)",
        )
        for index in (1, 2, 3)
    ),
    # Region-local widen replicas (2026-12-24 21:00 EST). DeepSeek and Mistral replicas are not added:
    # their rno2a gauges are near idle and their limit is rollout feed, not serving capacity.
    *(
        Root(
            name=f"teacher-kimi-widen-{index}",
            endpoint="teacher-kimi",
            model_config="penfever/Kimi-K3.1-Pro-REAP50.yaml",
            cluster="cw-rno2a",
            model_location=KIMI_RNO2A_SNAPSHOT,
            description=f"teacher-fleet: Kimi rno2a widen replica {index} from the staged rno2a snapshot (guarded)",
        )
        for index in (1, 2)
    ),
    Root(
        name="teacher-muse-widen-1",
        endpoint="teacher-muse",
        model_config="unsloth/Muse-Spark-Open-816B-A42B-NVFP4.yaml",
        cluster="cw-us-east-02a",
        worker_env=EAST02A_CACHE,
        description="teacher-fleet: Muse 02a widen replica from the staged 02a serving cache (guarded)",
    ),
    # GLM and Hy4 had no rno2a presence at all, so every #155 shard that needs their graded rows had to
    # run on west-01a. They take a region-suffixed endpoint because a name takes instances[0] of every
    # registration and the rollout client does not filter by cluster; the served model alias stays the
    # catalog's production name. Weights come from the region-local cache that
    # stage_regional_weights.py fills, so a replica stages from its own bucket.
    Root(
        name="teacher-glm-rno2a",
        model_config="cyankiwi/GLM-5.3-AWQ-INT4.yaml",
        cluster="cw-rno2a",
        instances=3,
        max_in_flight=16,
        worker_env=RNO2A_CACHE,
        description="teacher-fleet: GLM-5.3 text-only, 3 rno2a replicas off the staged region cache (guarded)",
    ),
    Root(
        name="teacher-hy4-rno2a-n5",
        endpoint="teacher-hy4-rno2a",
        model_config="RedHatAI/Hy4-NVFP4.yaml",
        cluster="cw-rno2a",
        instances=5,
        max_in_flight=16,
        worker_env=RNO2A_CACHE,
        description="teacher-fleet: Hy4 image-enabled, 5 rno2a replicas off the staged region cache (guarded)",
    ),
    # 02a copy of the same pair, 2 replicas each, ruled in at 23:25 EST once the driver's re-deal was
    # actually loading the rno2a endpoints (engine counters above zero on all six workers).
    Root(
        name="teacher-glm-02a",
        model_config="cyankiwi/GLM-5.3-AWQ-INT4.yaml",
        cluster="cw-us-east-02a",
        instances=2,
        max_in_flight=16,
        worker_env=EAST02A_CACHE,
        description="teacher-fleet: GLM-5.3 text-only, 2 02a replicas off the staged region cache (guarded)",
    ),
    Root(
        name="teacher-hy4-02a-n4",
        endpoint="teacher-hy4-02a",
        model_config="RedHatAI/Hy4-NVFP4.yaml",
        cluster="cw-us-east-02a",
        instances=4,
        max_in_flight=16,
        worker_env=EAST02A_CACHE,
        description="teacher-fleet: Hy4 image-enabled, 4 02a replicas off the staged region cache (guarded)",
    ),
)


def job_states(checkout: Path) -> dict[str, tuple[str, int, int]]:
    """Return root state, live replica count and waiting replica count for every job under the prefix.

    ``waiting`` counts children that are not running yet but are also not terminal, i.e. replicas held at
    ``SchedulingGated`` because the cluster has no free node. They belong to the replica set the root was
    submitted with, so they must not read as a short fleet.
    """
    listing = subprocess.run(
        ["uv", "run", "iris", "--cluster", HUB, "job", "list", "--prefix", JOB_PREFIX, "--limit", "400"],
        cwd=checkout,
        capture_output=True,
        text=True,
        check=True,
    )
    states: dict[str, tuple[str, int, int]] = {}
    children: dict[str, Counter[str]] = {}
    for line in listing.stdout.splitlines():
        match = LIST_LINE.match(line)
        if not match:
            continue
        job, state = match.group("job"), match.group("state")
        parent, marker, _ = job.partition("/inference-")
        if marker:
            children.setdefault(parent, Counter())[state] += 1
            continue
        states[parent] = (state, 0, 0)

    def replica_counts(job: str) -> tuple[int, int]:
        counts = children.get(job, Counter())
        return counts["running"], counts["building"] + counts["pending"]

    return {job: (state, *replica_counts(job)) for job, (state, _, _) in states.items()}


def evaluate(root: Root, observed: tuple[str, int, int] | None) -> str | None:
    """Return a repair reason, or None when the root looks healthy."""
    if observed is None:
        return "root job is absent"
    state, live, waiting = observed
    if state != "running":
        return f"root state is {state}"
    if root.instances == 1:
        return None
    if live + waiting == 0:
        # A brokered root creates its worker jobs from inside the broker, so a root that is running but has
        # no children yet is still starting. Resubmitting it would only be refused (the name exists).
        return None
    if live + waiting < root.instances:
        expected = root.instances
        return f"{live}/{expected} replicas running, {waiting} waiting"
    return None


def load_streak() -> dict[str, int]:
    if not STATE_FILE.exists():
        return {}
    return json.loads(STATE_FILE.read_text())


def save_streak(streak: dict[str, int]) -> None:
    STATE_FILE.write_text(json.dumps(streak, indent=2, sort_keys=True) + "\n")


def repair(root: Root, checkout: Path) -> str:
    """Resubmit one root and return the job id the launcher reports."""
    result = subprocess.run(root.serve_args(), cwd=checkout, capture_output=True, text=True, check=False)
    for line in (result.stdout + result.stderr).splitlines():
        if line.startswith("job "):
            return line.split()[1]
    detail = (result.stderr or result.stdout).strip().splitlines()
    raise RuntimeError(f"{root.name}: launcher failed: {detail[-1] if detail else 'no output'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=None, help="Marin checkout the launcher runs in")
    parser.add_argument("--dry-run", action="store_true", help="report repairs without submitting")
    parser.add_argument("--spec", action="store_true", help="print the fleet spec and exit")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.spec:
        print(json.dumps([asdict(root) for root in FLEET], indent=2))
        return 0

    configured = args.checkout or os.environ.get("MARIN_CHECKOUT")
    if configured is None:
        parser.error("pass --checkout or set MARIN_CHECKOUT to the Marin checkout the fleet was launched from")
    checkout = Path(configured).expanduser().resolve()
    if not (checkout / "experiments/evaluation/serve/models").is_dir():
        parser.error(f"{checkout} is not a Marin checkout")

    observed = job_states(checkout)
    streak = load_streak()
    repaired: list[str] = []
    for root in FLEET:
        reason = evaluate(root, observed.get(f"{JOB_ROOT}/{root.name}"))
        if reason is None:
            streak.pop(root.name, None)
            continue
        streak[root.name] = streak.get(root.name, 0) + 1
        if streak[root.name] < FAILURES_TO_REPAIR:
            logger.info("%s: %s (%d/%d before repair)", root.name, reason, streak[root.name], FAILURES_TO_REPAIR)
            continue
        if args.dry_run:
            logger.info("%s: would resubmit (%s)", root.name, reason)
            continue
        logger.warning("%s: resubmitting after %d bad passes (%s)", root.name, FAILURES_TO_REPAIR, reason)
        repaired.append(f"{root.name}: {repair(root, checkout)}")
        streak.pop(root.name, None)
    save_streak(streak)
    print(f"GUARD roots={len(FLEET)} repaired={len(repaired)}")
    for line in repaired:
        print(f"REPAIRED {line}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
