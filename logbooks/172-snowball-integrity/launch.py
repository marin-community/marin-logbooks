# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch from the isolated campaign checkout with the study's Iris client."""

import argparse
import hashlib
import io
import json
import os
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

from iris.cli.connect import open_iris_client
from iris.cluster.client.bundle import create_workspace_zip
from iris.cluster.constraints import CLUSTER_CONSTRAINT_KEY, Constraint, ConstraintOp
from iris.cluster.types import Entrypoint, EnvironmentSpec, ResourceSpec
from iris.rpc import job_pb2
from iris.rpc.proto_display import priority_band_value
from marin.evaluation import runner

from experiments.evaluation import cli
from experiments.evaluation.campaigns.ih172.release_practice import prompts, run

ISSUE = "https://github.com/marin-community/marin-logbooks/issues/172"
CAMPAIGN = "75a5690b0ff2e1510d73e576649e3e059f06da9a"
CHECKPOINT = "c26f988a85a86e5cfcffc70c165fe97fc6164b82952dc2012857d45402e6d2f6"
YAML = [
    "3e5e42f19016a6c6a72b568add86f4473888f7fdcaa140634127ad7bb59d4ecd",
    "8384e1c81f0f199fc189fa325792b7b574665abc7aa5fbf53c7b2e2fd2c6c09a",
    "f7b69226dad1ce1b52ec88bf0ab1beeaf8ce1b359a67efb9aa1c698fb5d561c9",
]
PACKAGE = Path("experiments/evaluation/campaigns/ih172")
STUDY = Path(__file__).resolve().parents[2]
SOURCE = STUDY / "experiments/post_training/capabilities172"
PRIORITY = priority_band_value("interactive")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def check_workspace():
    with ZipFile(io.BytesIO(create_workspace_zip(Path.cwd()))) as archive:
        for name in ("release_meter", "release_practice", "release_parity", "marker_policy", "processor", "worker"):
            directory = Path(__file__).parent if name in {"worker", "processor"} else SOURCE
            assert archive.read(str(PACKAGE / f"{name}.py")) == (directory / f"{name}.py").read_bytes()
        assert archive.read(str(PACKAGE) + "_release_meter.py") == (SOURCE / "release_meter.py").read_bytes()
        assert digest(archive.read(str(PACKAGE / "generation_config.json"))) == (
            "fef404c3c02c0c5120a18a55820caac75222b507f27e1aef0e4cd482ba887d73"
        )
        for line in Path(__file__).with_name("runtime.sha256").read_text().splitlines():
            checksum, path = line.split()
            assert digest(archive.read(path)) == checksum
        assert not any(".launch-snapshots/" in path or "scratch/" in path for path in archive.namelist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("records", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("arm", choices=["control", "guard", "pass", "nativeguard", "asyncguard"])
    parser.add_argument("run_id")
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    check_workspace()
    items = prompts((args.records / "practice/practice.jsonl").read_bytes())
    assert len(items) == 256
    snapshot = json.loads(args.snapshot.read_bytes())
    assert snapshot["pins"]["marin"] == CAMPAIGN
    files = [Path(f["source"]) for f in snapshot["files"]]
    assert [digest(p.read_bytes()) for p in files] == YAML
    model = cli.resolve_model_config(None, files[0])
    receipt = (args.records / "boxperiod/boxperiod.manifest").read_bytes()
    assert digest(receipt) == CHECKPOINT
    assert model.revision == "6783e9743478bd25a9ce03ab3460e84d6a9814b0"
    options = ("--generation-config", str(PACKAGE))
    if args.arm != "asyncguard":
        options += ("--no-async-scheduling",)
    if args.arm in {"nativeguard", "asyncguard"}:
        options += ("--worker-cls", "experiments.evaluation.campaigns.ih172.worker.BoundaryWorker")
    elif args.arm != "control":
        processor = {"guard": "Boundaries", "pass": "PassThrough"}[args.arm]
        options += ("--logits-processors", f"experiments.evaluation.campaigns.ih172.processor:{processor}")
    model = replace(
        model,
        name="ih172-release28-boxperiod",
        location=json.loads(receipt)["uri"],
        identity="boxperiod-" + CHECKPOINT,
        revision=None,
        tokenizer=model.location,
        tokenizer_revision=model.revision,
        serve=replace(model.serve, vllm_extra_args=(*options, *model.serve.vllm_extra_args)),
    )
    spec = cli.LaunchSpec(
        model=model,
        evals=(),
        harbor_definitions=(),
        evalchemy_definitions=tuple(
            cli.EvalchemyDefinition(name=cli.canonical_served_name(p.stem), config_path=p) for p in files[1:]
        ),
        platform=cli.default_platform(model),
        accelerator=None,
        limit=50,
        records_prefix=None,
        submission_cluster=cli.EVALUATION_CONTROLLER_CLUSTER,
        federated_cluster="cw-rno2a",
        priority_band=PRIORITY,
        version="ih172-release28-meter",
    )
    batch = replace(cli.prepare_evaluation_batch(spec), capability_origin=None)
    assert batch.priority_band == PRIORITY and not batch.secret_env and not batch.judge
    hardware = batch.accelerator
    assert hardware.target_cluster == "cw-rno2a" and hardware.gpu_type == "H100" and hardware.gpu_count == 8
    name = f"ih172-integrity-{args.arm}-{args.run_id}"
    destination = os.environ["MARIN_PREFIX"] + "/integrity/" + name
    assert destination.startswith("s3://")
    for key in runner.EVAL_ENV_KEYS:
        os.environ.pop(key, None)
    print(name, hardware.gpu_type, hardware.gpu_count, "interactive", flush=True)
    if not args.submit:
        return
    with open_iris_client(config_file=STUDY / "lib/iris/config/marin.yaml", workspace=Path.cwd()) as client:
        with (STUDY / "scratch" / f"{name}.lock").open("x") as stream:
            print(name, destination, batch.api_model, file=stream, flush=True)
            job = client.submit(
                entrypoint=Entrypoint.from_callable(run, batch, items, destination),
                name=name,
                resources=ResourceSpec(cpu=4.0, memory="16g", disk="80g"),
                environment=EnvironmentSpec(env_vars={}),
                constraints=[
                    Constraint.create(key=CLUSTER_CONSTRAINT_KEY, op=ConstraintOp.EQ, value=hardware.target_cluster)
                ],
                max_retries_failure=0,
                max_retries_preemption=0,
                priority_band=PRIORITY,
                tags=job_pb2.JobTags(category="evaluation", gh_issue=ISSUE),
                description=f"Snowball boxperiod reasoning boundary comparison, {args.arm} arm on frozen practice",
            )
            print(job.job_id, file=stream, flush=True)
            print("submitted", job.job_id)


if __name__ == "__main__":
    main()
