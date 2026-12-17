# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Resume /benfeuer/sftscale134-phase2b-eval-seed0-v1 from its original revision and tree hash, keeping all 674/800 finished trials."""

import argparse
from dataclasses import replace

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec, gpu_device
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from rigging.provenance import LAUNCH_PROVENANCE_ENV, launch_provenance
from rigging.secrets import SecretBehavior

ROOT = "s3://marin-rno2a/marin/experiments/sftscale134/phase2b-v1"
SEED0_REVISION = "6b689ee568a3575c6a71d1dc4f16dd43f0aecf70"
SEED0_TREE_HASH = "b94d9c568f"  # verified against harbor_resume_identity.json in ...-afd689fd2b5c52818ea3673c1e131ac7

BOOTSTRAP = """
export GIT_TERMINAL_PROMPT=0
if [ -z "${DAYTONA_API_KEY:-}" ] && [ -f "${RIGGING_SECRETS_DIR:-/run/rigging/secrets}/DAYTONA_EVAL_API_KEY" ]; then
  export DAYTONA_API_KEY="$(cat "${RIGGING_SECRETS_DIR:-/run/rigging/secrets}/DAYTONA_EVAL_API_KEY")"
fi
test -n "${DAYTONA_API_KEY:-}" || { echo "Missing DAYTONA_API_KEY (checked ${RIGGING_SECRETS_DIR:-/run/rigging/secrets}/DAYTONA_EVAL_API_KEY)" >&2; exit 1; }
git init --quiet
git fetch --quiet --depth=1 --no-tags https://github.com/marin-community/marin-logbooks.git "$MARIN_GIT_SHA"
git checkout --quiet --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$MARIN_GIT_SHA"
uv sync --frozen --all-packages --no-dev --extra cpu
# This worker cannot reach controller-backed telemetry under Internet egress.
unset IRIS_CONTROLLER_ADDRESS
exec uv run --no-sync python -u logbooks/134-snowball-sft-scaling/phase2b_evaluate.py
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-name", default="sftscale134-phase2b-eval-seed0-v4")
    parser.add_argument("--priority", choices=("batch", "interactive"), default="batch")
    parser.add_argument("--revision", default=SEED0_REVISION)
    parser.add_argument("--tree-hash", default=SEED0_TREE_HASH)
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    provenance = replace(
        launch_provenance(),
        tree_hash=args.tree_hash,
        base_commit=args.revision[:10],
        dirty=False,
    )
    if args.dry_run:
        print(
            f"DRY RUN {args.job_name} rev={args.revision} tree={args.tree_hash} "
            f"size={args.size} priority={args.priority}"
        )
        return

    with connect_controller(cluster_name="marin") as endpoint:
        client = IrisClient.remote(endpoint.url, credentials=endpoint.credentials)
        job = client.submit(
            entrypoint=Entrypoint.from_command("bash", "-euc", BOOTSTRAP),
            name=args.job_name,
            resources=ResourceSpec(cpu=32, memory="256GB", disk="240GB", device=gpu_device("H100", 8)),
            environment=EnvironmentSpec(
                secret_refs=("secret/tasks/users/me/evals",),
                secret_behavior=SecretBehavior.ISOLATE,
                setup_scripts=[],
                env_vars={
                    "MARIN_GIT_SHA": args.revision,
                    LAUNCH_PROVENANCE_ENV: provenance.to_json(),
                    "MARIN_PREFIX": ROOT,
                    "MARIN_TEMP_PREFIX": "s3://marin-rno2a/tmp",
                    "PHASE2B_ARM": "sft",
                    "PHASE2B_SEED": "0",
                    **({"PHASE2B_SIZE": str(args.size)} if args.size is not None else {}),
                    "PYTHONPATH": ".",
                },
            ),
            constraints=[Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-rno2a")],
            priority_band=priority_band_value(args.priority),
            egress_policy=job_pb2.EGRESS_POLICY_ALLOWLIST,
            egress_allow=(
                "app.daytona.io",
                "*.app.daytona.io",
                "s3.us-east-1.amazonaws.com:443",
                "github.com",
                "*.github.com",
                "*.githubusercontent.com",
                "cwobject.com",
                "*.cwobject.com",
                "huggingface.co",
                "*.hf.co",
                "pypi.org",
                "files.pythonhosted.org",
            ),
            tags=job_pb2.JobTags(
                category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"
            ),
            description=(
                f"Evaluate Phase 2b sft n{args.size} seed 0 (SWE-100, 8 attempts)"
                if args.size is not None
                else "Resume Phase 2b sft seed 0 (126/800 remaining trials, keeping 674 finished trials)"
            ),
        )
        print(f"{job.job_id} {args.revision}", flush=True)


if __name__ == "__main__":
    main()
