# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Submit the Internet-only evaluation without an Iris workspace bundle."""

import argparse
from dataclasses import replace

from iris.cli.connect import connect_controller
from iris.client.client import IrisClient
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec, gpu_device
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from phase2b_evaluate import ROOT, RUN_ID
from rigging.provenance import LAUNCH_PROVENANCE_ENV, git_output, launch_provenance
from rigging.secrets import SecretBehavior, get_secret, require_secret

BOOTSTRAP = """
export GIT_TERMINAL_PROMPT=0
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
    parser.add_argument("--job-name", default=RUN_ID)
    parser.add_argument("--priority", choices=("batch", "interactive"), default="batch")
    parser.add_argument("--revision", default="HEAD")
    parser.add_argument("--arm", choices=("base", "sft", "timeout8x"), default="base")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=None)
    args = parser.parse_args()
    revision = git_output(["rev-parse", "--verify", f"{args.revision}^{{commit}}"], None)
    # Harbor fingerprints the worker's evaluator through the launch provenance.
    provenance = replace(
        launch_provenance(),
        tree_hash=git_output(["rev-parse", "--short", f"{revision}^{{tree}}"], None),
        base_commit=git_output(["rev-parse", "--short", revision], None),
        dirty=False,
    )
    daytona = get_secret("DAYTONA_EVAL_API_KEY") or require_secret("DAYTONA_API_KEY")
    hf_token = get_secret("HF_READ_TOKEN")
    secrets = {"DAYTONA_API_KEY": daytona}
    if hf_token:
        secrets["HF_TOKEN"] = hf_token

    # The pod can fetch the public source revision. A bundled workspace would
    # make the init container contact the private Iris controller.
    with connect_controller(cluster_name="marin") as endpoint:
        client = IrisClient.remote(endpoint.url, credentials=endpoint.credentials)
        job = client.submit(
            entrypoint=Entrypoint.from_command("bash", "-euc", BOOTSTRAP),
            name=args.job_name,
            resources=ResourceSpec(cpu=32, memory="256GB", disk="240GB", device=gpu_device("H100", 8)),
            environment=EnvironmentSpec(
                secrets=secrets,
                secret_behavior=SecretBehavior.ISOLATE,
                setup_scripts=[],
                env_vars={
                    "MARIN_GIT_SHA": revision,
                    LAUNCH_PROVENANCE_ENV: provenance.to_json(),
                    "MARIN_PREFIX": ROOT,
                    "MARIN_TEMP_PREFIX": "s3://marin-rno2a/tmp",
                    "PHASE2B_ARM": args.arm,
                    "PHASE2B_SEED": str(args.seed),
                    **({"PHASE2B_SIZE": str(args.size)} if args.size is not None else {}),
                    "PYTHONPATH": ".",
                },
            ),
            constraints=[Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value="cw-rno2a")],
            priority_band=priority_band_value(args.priority),
            egress_policy=job_pb2.EGRESS_POLICY_INTERNET,
            tags=job_pb2.JobTags(
                category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"
            ),
            description=f"Evaluate the Phase 2b {args.arm} arm with the October single-command SWE protocol",
        )
        print(f"{job.job_id} {revision}", flush=True)


if __name__ == "__main__":
    main()
