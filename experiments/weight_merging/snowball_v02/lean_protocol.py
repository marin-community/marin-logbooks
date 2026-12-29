# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Replay the Lean evaluation harness from marin-community/marin-logbooks issue 152."""

import argparse
import importlib
import json
import logging
import tempfile
import time
from dataclasses import replace
from math import ceil
from pathlib import Path

import yaml
from iris.client.client import iris_ctx
from iris.cluster.types import JobName, ResourceSpec
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import serving_geometry
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.provenance import Provenance

from experiments.weight_merging.snowball_v02.lean_regional_serving import regional_accelerator, relay_candidate

PROTOCOL_REVISION = "04b4b3951d46d456e0d53ce276b7954e9266efc4"
CHECKPOINTS = "s3://marin-rno2a/marin/checkpoints/snowball/v02-merge-20261226"
RECORDS = "s3://marin-rno2a/marin/experiments/snowball-v02-merge-20261226/lean-evals"
REGIONAL_RECORDS = {
    "cw-us-east-08a": "s3://marin-us-east-08a/tmp/ttl=14d/eval-replay/snowball-v02-merge-20261226/lean-evals",
    "cw-us-east-02a": "s3://marin-us-east-02a/tmp/ttl=14d/eval-replay/snowball-v02-merge-20261226/lean-evals",
}
TOKENIZER = "open-athena/Marin-Snowball-67B-A2B-v0.2"
TOKENIZER_REVISION = "b6bec6aa5681a117ac511ed92538df652684c877"
PROTOCOL_ROOT = Path("experiments/lean_snowball")
logger = logging.getLogger(__name__)
# This runner reads Snowball exports from a different checkout and depends on their on-disk marker.
EXPORT_INCOMPLETE_MARKER = ".merge-incomplete"
MODES = {
    "compiler": (
        "model-arm3-both-7p26-hf-262k.yaml",
        "evals-compiler-v3.yaml",
        ("minif2f-compiler-avg8", "proofnet-verified-compiler-avg8"),
    ),
    "one-reply": ("model-arm3-both-7p26.yaml", "evals-one-reply.yaml", ("minif2f-avg8",)),
}


def checkpoint_path(variant: str) -> str:
    if variant == "control":
        return prefix_join(CHECKPOINTS, "inputs/v02")
    return prefix_join(CHECKPOINTS, variant)


def checkpoint(variant: str) -> str:
    model_path = checkpoint_path(variant)
    audit_name = f"{variant}.json"
    while (
        not StoragePath(prefix_join(CHECKPOINTS, f"provenance/{audit_name}")).exists()
        or StoragePath(prefix_join(model_path, EXPORT_INCOMPLETE_MARKER)).exists()
    ):
        time.sleep(30)
    return model_path


def run(
    variant: str,
    mode: str,
    resume_families: tuple[str, ...] = (),
    *,
    proofnet_concurrency: int = 24,
    inference_instances: int = 1,
    wait_for_predecessor: str | None = None,
    regional_candidates: tuple[str, ...] = (),
    regional_cluster: str = "cw-us-east-08a",
    wait_for_archive_root: str | None = None,
) -> None:
    commit = Provenance.capture().base_commit
    if len(commit) < 10 or not PROTOCOL_REVISION.startswith(commit):
        raise ValueError("Lean evaluation requires the pinned harness checkout")
    launcher = importlib.import_module("experiments.lean_snowball.launch_evals")
    model_file, evaluation_file, eval_names = MODES[mode]
    if unknown := set(resume_families) - set(eval_names):
        raise ValueError(f"Families do not belong to {mode}: {sorted(unknown)}")
    if proofnet_concurrency < 1 or inference_instances < 1:
        raise ValueError("Concurrency and inference instances must be positive")
    resuming_proofnet = mode == "compiler" and resume_families == ("proofnet-verified-compiler-avg8",)
    if (
        proofnet_concurrency != 24
        or inference_instances != 1
        or wait_for_predecessor
        or regional_candidates
        or wait_for_archive_root
    ) and not resuming_proofnet:
        raise ValueError("Parallelism overrides require a ProofNet-only resume")
    records_prefix = REGIONAL_RECORDS[regional_cluster] if regional_candidates else RECORDS
    if wait_for_archive_root:
        context = iris_ctx()
        if (
            not regional_candidates
            or context.client is None
            or context.job_id is None
            or not wait_for_archive_root.startswith("sv02m-")
        ):
            raise ValueError("The archive copy predecessor must be a campaign root in this Iris region")
        context.client.job(JobName.root(context.job_id.user, wait_for_archive_root)).wait(timeout=float("inf"))
    model = yaml.safe_load((PROTOCOL_ROOT / model_file).read_text())
    model.pop("revision", None)
    model.update(
        name=f"sv02m-{variant}-{mode}",
        identity=f"sv02m-{variant}",
        location=checkpoint_path(variant) if regional_candidates else checkpoint(variant),
        tokenizer=TOKENIZER,
        tokenizer_revision=TOKENIZER_REVISION,
    )
    settings = yaml.safe_load((PROTOCOL_ROOT / evaluation_file).read_text())
    # Two concurrent compiler suites share one H100x8 replica, whose proxy allows 64 requests.
    for name in eval_names:
        settings["evaluations"][name]["run"]["concurrency"] = 24 if mode == "compiler" else 8
    if resuming_proofnet:
        settings["evaluations"]["proofnet-verified-compiler-avg8"]["run"]["concurrency"] = proofnet_concurrency
    if mode == "one-reply":
        settings["evaluations"]["minif2f-avg8"]["run"]["task_machine"] = {
            "backend": "daytona",
            "image_build": "declarative",
            "cpus": 4,
            "memory_mb": 8192,
            "storage_mb": 10240,
        }
    with tempfile.TemporaryDirectory(prefix="snowball-lean-config-") as directory:
        model_config = Path(directory) / "model.yaml"
        eval_config = Path(directory) / "evaluations.yaml"
        model_config.write_text(yaml.safe_dump(model))
        eval_config.write_text(yaml.safe_dump(settings))
        spec = launcher.build_spec(
            model_config=model_config,
            evaluation_config=eval_config,
            eval_names=eval_names,
            run_id=f"sv02m-{variant}-{mode}" if mode == "compiler" else f"sv02m-{variant}-{mode}-daytona10",
            records_prefix=records_prefix,
            instances=inference_instances,
        )
        if resume_families:
            spec = replace(spec, priority_band=priority_band_value("interactive"))
        if regional_candidates:
            spec = replace(
                spec,
                submission_cluster=regional_cluster,
                federated_cluster=regional_cluster,
                curated_worker_resources=(
                    ResourceSpec(cpu=12, memory="96g", disk="96g") if regional_cluster == "cw-us-east-08a" else None
                ),
            )
        batch = launcher.prepare_evaluation_batch(spec)
    manifest = {
        "protocol_revision": PROTOCOL_REVISION,
        "grader_backend": "local" if mode == "compiler" else "daytona-pinned-10gib",
        "records_prefix": batch.records_prefix,
        "runs": {
            name: evaluation.identity.run_id for name, evaluation in zip(eval_names, batch.evaluations, strict=True)
        },
    }
    manifest_path = StoragePath(prefix_join(records_prefix, f"launch/{variant}-{mode}.json"))
    if resume_families:
        previous = json.loads(manifest_path.read_text())
        if (
            previous["records_prefix"] != RECORDS
            or previous["protocol_revision"] != manifest["protocol_revision"]
            or previous["runs"] != manifest["runs"]
        ):
            raise ValueError(f"Resume would change the recorded run identity for {variant} {mode}")
        if regional_candidates:
            run_id = manifest["runs"][resume_families[0]]
            results = prefix_join(records_prefix, f"{run_id}/results")
            copied = json.loads(StoragePath(prefix_join(results, ".verified-copy-manifest.json")).read_text())
            if copied["source"] != prefix_join(RECORDS, f"{run_id}/results") or copied["destination"] != results:
                raise ValueError("The regional archive replica does not match the recorded ProofNet run")
            logger.info("Verified regional resume of %s from %s", run_id, results)
        batch = replace(
            batch,
            evaluations=tuple(
                evaluation
                for name, evaluation in zip(eval_names, batch.evaluations, strict=True)
                if name in resume_families
            ),
        )
    else:
        manifest_path.write_text(json.dumps(manifest))
    if resuming_proofnet:
        batch = replace(batch, candidate_requests_per_instance=ceil(proofnet_concurrency / inference_instances))
    if wait_for_predecessor:
        context = iris_ctx()
        if context.client is None or context.job_id is None:
            raise RuntimeError("The predecessor handoff requires an Iris job context")
        if not wait_for_predecessor.startswith(f"sv02m-lean-eval-{variant}-proofnet-"):
            raise ValueError("The predecessor must be a ProofNet root for this variant")
        predecessor = JobName.root(context.job_id.user, wait_for_predecessor)
        if predecessor == context.job_id.root_job:
            raise ValueError("The current root cannot be its own predecessor")
        logger.info("Validated run identity for %s. Waiting for predecessor %s.", variant, predecessor)
        context.client.job(predecessor).wait(timeout=float("inf"), raise_on_failure=False)
    if regional_candidates:
        if not batch.api_model:
            raise ValueError("The regional candidate requires the frozen served model name")
        accelerator = regional_accelerator(regional_cluster)
        assert accelerator.gpu_type is not None
        instances = len(regional_candidates)
        serve = replace(batch.model.serve, instances=instances)
        hint = replace(batch.model.resource_hint, gpu={accelerator.gpu_type: accelerator.gpu_count})
        geometry = serving_geometry(serve, accelerator, hint)
        with relay_candidate(
            regional_candidates, batch.api_model, proofnet_concurrency, model["evaluation_request_timeout"]
        ) as candidate:
            launcher.run_evaluation_group(
                replace(
                    batch,
                    external_candidate=candidate,
                    accelerator=replace(accelerator, geometry=geometry),
                    instances=instances,
                    model=replace(batch.model, serve=serve, resource_hint=hint),
                )
            )
        return
    launcher.run_evaluation_group(batch)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant")
    parser.add_argument("mode", choices=tuple(MODES))
    parser.add_argument("--resume-families", nargs="+", default=())
    parser.add_argument("--proofnet-concurrency", type=int, default=24)
    parser.add_argument("--inference-instances", type=int, default=1)
    parser.add_argument("--wait-for-predecessor")
    parser.add_argument("--regional-candidates", nargs=2, default=())
    parser.add_argument("--regional-cluster", choices=tuple(REGIONAL_RECORDS), default="cw-us-east-08a")
    parser.add_argument("--wait-for-archive-root")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    configure_coreweave_s3()
    run(
        args.variant,
        args.mode,
        tuple(args.resume_families),
        proofnet_concurrency=args.proofnet_concurrency,
        inference_instances=args.inference_instances,
        wait_for_predecessor=args.wait_for_predecessor,
        regional_candidates=tuple(args.regional_candidates),
        regional_cluster=args.regional_cluster,
        wait_for_archive_root=args.wait_for_archive_root,
    )


if __name__ == "__main__":
    main()
