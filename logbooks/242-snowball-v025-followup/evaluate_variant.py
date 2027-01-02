# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch the December policy for a measured Snowball intervention."""

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from artifact_sources import BUCKET, EVAL_ROOT, RUN_MANIFEST
from evalrecords.policy_runs import PolicyRunId
from evalrecords.records import read_record
from fray.types import JobTags
from iris.rpc import job_pb2
from marin.evaluation.model_config import load_model_config
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.provenance import Provenance

from experiments.evaluation.policy.commands import _submit_batches, cli
from experiments.evaluation.policy.identity import CheckoutState
from experiments.evaluation.policy.plan import plan_launch, prepare_model
from experiments.evaluation.policy.versions import POLICIES

VARIANTS = ("static-brake", "snappy")
RL_CHECKPOINTS = ("rl-best", "rl-final")
EAST_BUCKET = "s3://marin-us-east-08a"
PUBLIC_REGIONS = {
    "cw-rno2a": BUCKET,
    "cw-us-east-02a": "s3://marin-us-east-02a",
}
EAST02_RECORDS = f"{PUBLIC_REGIONS['cw-us-east-02a']}/marin/evals"
DECEMBER_POLICY = "marin-2026-12-10"


def matched_model(variant: str, checkpoint: str) -> dict:
    """Resolve the December baseline's serving pins for a new checkpoint."""
    runs = json.loads(RUN_MANIFEST.read_text())
    control = read_record(f"{EVAL_ROOT}/{runs['gpqa-diamond']}/record.json").model
    original = control.source_config or control.config
    if original is None:
        raise ValueError("The baseline record must pin the model serving configuration")
    model = original.model_dump(mode="json", exclude_none=True)
    model.update(name=f"snowball-v025-{variant}", location=checkpoint)
    if variant in RL_CHECKPOINTS:
        # Keep the baseline's serving ranks on the East 08A accelerator fleet.
        resources = model["resource_hint"]
        resources["gpu"] = {"GB200": resources["gpu"]["H100"]}
    model.pop("identity", None)
    model.pop("revision", None)
    return model


def resume_east02(
    model_file: Path, variant: str, census: str, planning_prefix: Path, *, secret_refs: tuple[str, ...], dry_run: bool
) -> None:
    """Repartition existing December run IDs while retaining their resumable result roots."""
    configure_coreweave_s3()
    arm = "static" if variant == "static-brake" else variant
    rows = json.loads(StoragePath(census).read_text())["rows"]
    run_ids = {row["benchmark"]: row["run_id"] for row in rows if row["arm"] == arm and "run_id" in row}
    if set(run_ids) != set(json.loads(RUN_MANIFEST.read_text())) - {"ds-1000"}:
        raise ValueError("The recovery census must pin the 22 East 02A run IDs")
    provenance = Provenance.capture()
    commit = os.environ.get("MARIN_GIT_SHA", "")
    if (
        provenance.dirty
        or not provenance.base_commit
        or len(commit) != 40
        or not commit.startswith(provenance.base_commit)
    ):
        raise ValueError("MARIN_GIT_SHA must match the clean Iris bundle commit")
    # An isolated discovery prefix allows the stock planner to compile all pins
    # while the previous coordinators still hold the original run leases.
    plan = plan_launch(
        POLICIES[DECEMBER_POLICY],
        prepare_model(load_model_config(model_file)),
        baseline=False,
        checkout=CheckoutState(commit),
        evaluations=run_ids,
        records_prefix=str(planning_prefix),
        federated_cluster="cw-us-east-02a",
        priority_band=job_pb2.PRIORITY_BAND_BATCH,
        secret_refs=secret_refs,
        tags=JobTags(category="evaluation", gh_issue="marin-community/marin-logbooks#242"),
    )
    batches = []
    for batch in plan.batches:
        bound = []
        for evaluation in batch.evaluations:
            identity = evaluation.identity
            old_id = run_ids.pop(identity.eval_ref.name)
            if PolicyRunId.parse(old_id).base != PolicyRunId.parse(identity.run_id).base:
                raise ValueError(f"Recovery policy inputs changed for {identity.eval_ref.name}")
            resumed = replace(identity, run_id=old_id, output_dir=f"{EAST02_RECORDS}/{old_id}/results")
            bound.append(replace(evaluation, identity=resumed))
        for part in range(min(2, len(bound))):
            group = replace(
                batch,
                group_id=f"{batch.group_id}-p{part + 1}",
                records_prefix=EAST02_RECORDS,
                evaluations=tuple(bound[part::2]),
            )
            print(f"Resume {group.group_id} on {group.accelerator.label}, max_concurrent={group.max_concurrent}")
            for evaluation in group.evaluations:
                print(f"  {evaluation.identity.eval_ref.name} {evaluation.identity.run_id}")
            batches.append(group)
    if run_ids:
        raise ValueError(f"Planner omitted pinned runs {sorted(run_ids)}")
    if not dry_run:
        _submit_batches(batches, "cw-us-east-02a")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=(*VARIANTS, *RL_CHECKPOINTS))
    parser.add_argument("--weights", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--evaluations")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--secret-ref", action="append", default=[])
    parser.add_argument("--public-region", choices=PUBLIC_REGIONS)
    parser.add_argument("--resume-east02-census", help="Reuse the exact December run IDs in an East 02A recovery census")
    args = parser.parse_args()
    checkpoint = args.weights.rstrip("/")
    rl_model = args.variant in RL_CHECKPOINTS
    if rl_model:
        if args.public_region is not None:
            parser.error("RL checkpoints use the restricted East 08A region")
        bucket, cluster = EAST_BUCKET, "cw-us-east-08a"
    else:
        cluster = args.public_region or "cw-rno2a"
        bucket = PUBLIC_REGIONS[cluster]
    if "IRIS_OUTPUT_DIR" not in os.environ or not checkpoint.startswith(f"{bucket}/marin/"):
        parser.error(f"Use an Iris evaluation worker and checkpoint in {cluster}")
    if ("/private/" in checkpoint) != rl_model:
        parser.error("Use restricted storage for RL exports and public regional storage for intervention weights")
    if not (StoragePath(checkpoint) / "model.safetensors.index.json").exists():
        raise FileNotFoundError("The intervention weights must finish exporting before evaluation")
    if cluster == "cw-us-east-02a" and not (StoragePath(checkpoint) / ".verified-copy-manifest.json").exists():
        raise FileNotFoundError("The regional checkpoint copy must finish verification before evaluation")
    with TemporaryDirectory(prefix="snowball-variant-eval-") as temporary:
        file = Path(temporary) / "model.yaml"
        file.write_text(yaml.safe_dump(matched_model(args.variant, checkpoint), sort_keys=False))
        load_model_config(file)
        secret_refs = ("secret/tasks/users/me/evals", *args.secret_ref)
        if args.resume_east02_census is not None:
            if cluster != "cw-us-east-02a" or args.evaluations is not None or args.limit is not None:
                parser.error("The East 02A recovery resumes the complete pinned census at full size")
            resume_east02(
                file,
                args.variant,
                args.resume_east02_census,
                Path(temporary) / "discovery",
                secret_refs=secret_refs,
                dry_run=args.dry_run,
            )
            return
        options = [
            "launch",
            "--policy",
            DECEMBER_POLICY,
            "--priority",
            "batch",
            "--federated-cluster",
            cluster,
            "--worker-cluster",
            cluster,
            "--model-config",
            str(file),
            "--tracking-gh-issue",
            "marin-community/marin-logbooks#242",
        ]
        if args.dry_run:
            options.append("--dry-run")
        if args.evaluations is not None:
            options.extend(("--evaluations", args.evaluations))
        if args.limit is not None:
            options.extend(("--limit", str(args.limit)))
        for secret in secret_refs:
            options.extend(("--secret-ref", secret))
        cli.main(args=options)


if __name__ == "__main__":
    main()
