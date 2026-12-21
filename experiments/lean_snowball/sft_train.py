# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lean-on-Snowball 262k SFT presets (Arm 1 Goedel, Arm 2 #11648 Nemotron Lean, Arm 3 Both).

Follows #134 Phase 2b on Snowball 09-21 (16-bit weights, GrugMoeAdamHConfig 3e-4, 3% warmup,
cosine to 10%, batch 64, 16 nodes / 128 H100s on cw-rno2a, seq_len=262,144, local expert mesh).
"""

import argparse
import json
import os
from datetime import timedelta

from fray.types import ResourceConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.models.snowball import SnowballConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, lower
from marin.execution.step_runner import StepRunner
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.grug.moe.optimizer import GrugMoeAdamHConfig
from experiments.sft.launcher import HFModel, PreparedData, SFTPreset, SFTSpec

BASE_MODEL_RENO = "s3://marin-rno2a/marin/experiments/sftscale134/phase2-v1/base"
SFT_DATA_ROOT = "s3://marin-rno2a/marin/experiments/lean-snowball/sft-data"
SEQ_LEN = 262_144
BATCH_SIZE = 64
NODES = 16
EOS_TOKEN_IDS = (128001, 128009)

_PROD_XLA_FLAGS = (
    "--xla_gpu_shard_autotuning=false",
    "--xla_gpu_autotune_level=0",
    "--xla_gpu_enable_command_buffer=",
    "--xla_gpu_executable_terminate_timeout=300",
    "--xla_gpu_enable_latency_hiding_scheduler=true",
    "--xla_gpu_experimental_parallel_collective_overlap_limit=4",
    "--xla_gpu_memory_limit_slop_factor=85",
)
_PROD_ENV_VARS = (
    ("NCCL_ALGO", "NVLS,Ring"),
    ("NCCL_NVLS_ENABLE", "1"),
)


def _resources(nodes: int = NODES) -> ResourceConfig:
    return ResourceConfig.with_gpu(
        "H100",
        count=8,
        cpu=64,
        ram="1500GB",
        disk="500GB",
        replicas=nodes,
        preemptible=False,
    )


def _local_expert_mesh(nodes: int = NODES) -> MeshConfig:
    """Keep experts local (strictly dropless) with intra-node context=8 and cross-node data=nodes."""
    return MeshConfig(
        axes={"context": 8, "replica": 1, "model": 1, "expert": 1},
        dcn_axes={"data": nodes},
        compute_mapping={"batch": ["replica_dcn", "data", "expert"], "position": "context", "vocab": "model"},
    )


_BASE_MODEL = HFModel(
    model_ref=BASE_MODEL_RENO,
    model=SnowballConfig(moe_implementation="sonic", moe_capacity_factor=None),
    tokenizer_path=BASE_MODEL_RENO,
    eos_token_ids=EOS_TOKEN_IDS,
)

# Phase 2b of #134: GrugMoeAdamHConfig 3e-4, 3% warmup, cosine to 10%, wd=0, grad_clip=1.0
_PHASE2B_ADAMH = GrugMoeAdamHConfig(
    learning_rate=3e-4,
    adam_lr=3e-4,
    beta1=0.9,
    beta2=0.95,
    epsilon=1e-8,
    weight_decay=0.0,
    max_grad_norm=1.0,
    warmup=0.03,
    min_lr_ratio=0.1,
    lr_schedule="cosine",
)


def build_preset(
    *,
    arm: str,
    steps: int,
    version: str,
    keep_step: int | None = None,
    name_suffix: str = "",
    save_final_only: bool = False,
) -> SFTPreset:
    data_artifact = ArtifactStep.adopt(
        f"documents/lean-snowball/{arm}",
        version,
        f"{SFT_DATA_ROOT}/{arm}",
        kind=Artifact,
        read_only=True,
    )
    run_label = f"lean-snowball-{arm}{name_suffix}"
    if save_final_only:
        checkpointer = CheckpointerConfig(
            save_interval=timedelta(hours=24), keep=None, keep_last_temporary_checkpoints=0
        )
    else:
        keep_rules: list[dict] = []
        if keep_step is not None and 0 < keep_step < steps:
            keep_rules.append({"every": keep_step, "until": keep_step + 1})
        keep_rules.append({"every": max(1, steps), "until": None})
        checkpointer = CheckpointerConfig(
            save_interval=timedelta(minutes=20),
            keep=keep_rules,
            keep_last_temporary_checkpoints=2,
        )
    spec = SFTSpec(
        name=f"checkpoints/lean-snowball/{run_label}",
        version=version,
        model=_BASE_MODEL,
        chat_template=MARIN_CHAT_TEMPLATE,
        datasets=(),
        prepared_data=PreparedData(data_artifact, "data.json", BASE_MODEL_RENO),
        optimizer=_PHASE2B_ADAMH,
        mesh=_local_expert_mesh(NODES),
        seq_len=SEQ_LEN,
        pack=256,
        batch_size=BATCH_SIZE,
        num_train_steps=steps,
        mp="p=bfloat16,c=bfloat16,o=bfloat16",
        hf_save_dtype="bfloat16",
        per_device_parallelism=2,
        z_loss_weight=1e-4,
        token_weighted_accumulation=False,
        env_vars=_PROD_ENV_VARS,
        xla_flags=_PROD_XLA_FLAGS,
        checkpointer=checkpointer,
        wandb_project="lean-snowball-sft",
    )
    return SFTPreset(run_label, spec, _resources(NODES))


def _ensure_flat_train_manifest(arm: str) -> None:
    """Ensure data.json marks the train-only TreeCache with flat_cache=True so Levanter skips validation/."""
    arm_dir = f"{SFT_DATA_ROOT}/{arm}"
    manifest_path = StoragePath(arm_dir) / "data.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["auto_build_caches"] = False
    manifest["block_cross_document_attention"] = True
    manifest["shuffle"] = True
    manifest["stop_strategy"] = "restart"
    comp = manifest["components"][arm]
    comp["cache_dir"] = f"{arm_dir}/train"
    comp["flat_cache"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("arm1-goedel", "arm2-nemotron", "arm3-both"), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument(
        "--keep-step", type=int, default=None, help="Optional intermediate permanent checkpoint step (e.g. 3 passes)."
    )
    parser.add_argument("--version", default="2026.12.17.1")
    parser.add_argument("--name-suffix", default="")
    parser.add_argument("--commit", default=None, help="Launch git commit SHA to record in receipt.")
    parser.add_argument("--tree", default=None, help="Launch git tree hash to record in receipt.")
    parser.add_argument("--probe", action="store_true", help="Disable periodic checkpoints for a short timing probe.")
    parser.add_argument("--prefix", default="s3://marin-rno2a/marin", help="Marin artifact prefix for checkpoints.")
    parser.add_argument("--run", action="store_true", help="Launch training and HF export (otherwise dry-run).")
    args = parser.parse_args()

    os.environ["MARIN_PREFIX"] = args.prefix
    configure_coreweave_s3()
    if args.run:
        _ensure_flat_train_manifest(args.arm)
        receipt = {
            "arm": args.arm,
            "steps": args.steps,
            "keep_step": args.keep_step,
            "version": args.version,
            "name_suffix": args.name_suffix,
            "commit": args.commit,
            "tree": args.tree,
            "seq_len": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "nodes": NODES,
            "base_model": BASE_MODEL_RENO,
            "optimizer": (
                "GrugMoeAdamHConfig(lr=3e-4, adam_lr=3e-4, beta1=0.9, beta2=0.95, wd=0, grad_clip=1.0, warmup=0.03, cosine->0.1)"
            ),
        }
        receipt_dir = StoragePath(f"{args.prefix}/experiments/lean-snowball/sft-runs/{args.arm}{args.name_suffix}")
        receipt_dir.mkdirs()
        (receipt_dir / f"launch-{args.version}.json").write_text(json.dumps(receipt, indent=2) + "\n")
    preset = build_preset(
        arm=args.arm,
        steps=args.steps,
        version=args.version,
        keep_step=args.keep_step,
        name_suffix=args.name_suffix,
        save_final_only=args.probe,
    )
    model = preset.model()
    StepRunner().run([lower(model.step)], dry_run=not args.run)


if __name__ == "__main__":
    main()
