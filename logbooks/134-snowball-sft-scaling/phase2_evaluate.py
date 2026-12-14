# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Launch matched Harbor MiniSweAgent evaluations for the September models."""

import argparse
import hashlib
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

from eos_probe import check_eos_metadata, stage_export, verify_eos
from fray.types import JobTags
from iris.rpc.proto_display import priority_band_value
from marin.evaluation.hardware import Platform
from marin.evaluation.model_config import ModelConfig, load_model_config
from marin.evaluation.runner import EndpointRoute
from phase2_inputs import BASE, BASE_REVISION, ROOT
from phase2_prepare import CONTEXT, SEED
from phase2_train import RUN_ID
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath

from experiments.evaluation.evals import HarborDefinition
from experiments.evaluation.launch import LaunchSpec, prepare_evaluation_batch, run_evaluation_group

LANE = Path(__file__).parent
POLICY = LANE / "harbor-phase2/mini-swe.yaml"
EXPORT = "exports/snowball-0921-sft-v1/hf"
ORIGINAL_EVALS = "evals-v1"
REPAIRED_EVALS = "evals-eos-v1"
V4_EVALS = "evals-transport-v4"
EVAL_RECORDS = {"v1": ORIGINAL_EVALS, "v3": REPAIRED_EVALS, "v4": V4_EVALS}
RUN_SUFFIXES = {"v1": "v1", "v3": "eos-v1", "v4": "transport-v4"}
MAX_OUTPUT = 16_384
TEMPLATE_SHA256 = "b3f20bc21498407f2815dd1a6c26150192926ccf04f6324ca40a1209bff7d1de"


def model_config(root: StoragePath, arm: str) -> ModelConfig:
    template = json.loads((root / "tokenizer/tokenizer_config.json").read_text())["chat_template"]
    if hashlib.sha256(template.encode()).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("Phase 2 evaluation requires the pinned September native chat template")
    if arm == "base":
        location = str(root / "base")
        identity = f"{BASE}@{BASE_REVISION}"
    else:
        location = str(root / EXPORT)
        manifest = json.loads((root / EXPORT / "export-manifest.json").read_text())
        identity = f"{RUN_ID}@{manifest['export_id']}"
    serving = load_model_config(LANE / "model-n0.yaml")
    return replace(
        serving,
        name=f"sftscale134-phase2-{arm}",
        location=location,
        identity=identity,
        tokenizer=BASE,
        tokenizer_revision=BASE_REVISION,
        serve=replace(serving.serve, max_model_len=CONTEXT, chat_template=template),
        generation=replace(serving.generation, max_gen_toks=MAX_OUTPUT),
    )


def launch_spec(root: StoragePath, arm: str, *, version: str = "v1") -> LaunchSpec:
    model = model_config(root, arm)
    if version != "v1":
        model = stage_export(model)
    return LaunchSpec(
        model=model,
        evals=(HarborDefinition(name="swe100-mini-swe", config_path=POLICY),),
        platform=Platform.GPU,
        accelerator="H100x8",
        limit=None,
        records_prefix=str(root / EVAL_RECORDS[version]),
        submission_cluster="cw-rno2a",
        federated_cluster="cw-rno2a",
        priority_band=priority_band_value("batch" if version == "v4" else "interactive"),
        max_concurrent=1,
        instances=1,
        seed=SEED,
        run_id=f"sftscale134-phase2-{arm}-{RUN_SUFFIXES[version]}",
        description="September Snowball SWE-bench Verified, MiniSweAgent, eight attempts per task",
        tags=JobTags(category="evaluation", gh_issue="https://github.com/marin-community/marin-logbooks/issues/134"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["base", "sft"])
    rerun = parser.add_mutually_exclusive_group()
    rerun.add_argument("--eos-repaired", action="store_true")
    rerun.add_argument("--paired-v4", action="store_true")
    args = parser.parse_args()
    if args.eos_repaired and args.stage != "sft":
        parser.error("The EOS repair is specific to the SFT export")
    configure_coreweave_s3()
    root = StoragePath(ROOT)
    version = "v4" if args.paired_v4 else "v3" if args.eos_repaired else "v1"
    spec = launch_spec(root, args.stage, version=version)
    check_eos_metadata(spec.model)
    probe = None
    if version != "v1":
        filename = f"probe-{args.stage}.json" if args.paired_v4 else "probe.json"
        probe = partial(verify_eos, spec.model, root / EVAL_RECORDS[version] / filename)
    batch = prepare_evaluation_batch(spec)
    if args.paired_v4:
        # The host-side Harbor relay can reach the registered endpoint directly in Reno.
        batch = replace(
            batch,
            evaluations=tuple(replace(item, endpoint_route=EndpointRoute.DIRECT) for item in batch.evaluations),
        )
    run_evaluation_group(batch, candidate_preflight=probe)
