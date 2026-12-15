# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Contamination arms on the Snowflake ladder's SFT stage.

Each arm reruns the Snowflake SFT stage (``ladder.py --ladder overtrained``) from the released lce-262k checkpoint,
with the same recipe and schedule shape at a fixed fraction of its steps, plus one controlled change: corrupting
numbers in the SFT stores, or adding test documents (train-on-test). ``clean`` reruns the shortened stage unchanged
as the control.
"""

import argparse
import dataclasses
import json
import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from fray.types import ResourceConfig
from levanter.compat.hf_checkpoints import load_tokenizer
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run
from rigging.log_setup import configure_logging

from experiments.grug_sft import special_token_lr
from experiments.grug_sft.ladder import (
    DEFAULT_BATCH_TOKENS,
    OVERTRAINED_RUNGS,
    STORE_MANIFEST,
    SftContamination,
    Stage,
    stage_plans,
    stage_step,
)
from experiments.grug_sft.special_token_lr import ANCHORS, EXPECTED_ANCHOR_IDS

logger = logging.getLogger(__name__)
SOURCE_VERSION = "2026.10.19.2"
NAMESPACE = "users/dml/snowflake-contam"
WANDB_PROJECT = "snowflake-contam"
# Tokens per leak file with the 2026.09.18 SFT tokenizer, including EOS; one copy is 655 documents.
LEAK_TOKENS = {"leak1": 354_329, "leak4": 1_417_316, "leak16": 5_669_264}


class Platform(StrEnum):
    TPU = "tpu"
    GPU = "gpu"


@dataclass(frozen=True)
class PlatformInputs:
    """Where one platform reads the SFT stage's inputs.

    The TPU path reads Will's GCS us-central2 originals. The GPU path runs on Reno H100s and reads CoreWeave copies:
    the lce-262k end checkpoints (copied from GCS), the CoreWeave mirror of the same full-ab SFT stores, and the
    length-split replay subset Snowball's SFT drew from (one short and eight long copies per Harrier cell), standing in
    for Will's length-split skew8 replay, which exists only in GCS.
    """

    source_prefix: str
    leak_prefix: str
    stores_manifest: str
    replay_file: str
    tokenizer: str


PLATFORM_INPUTS = {
    Platform.TPU: PlatformInputs(
        source_prefix="gs://marin-us-central2/users/held/snowball-overtrained/d{width}/lce-262k/" + SOURCE_VERSION,
        leak_prefix="gs://marin-us-central2/users/dml/snowflake-contam/leak-olympiadbench-v1",
        stores_manifest=STORE_MANIFEST,
        replay_file="replay_skew8.json",
        tokenizer="gs://marin-us-central2/grug_sft/tokenizer/2026.09.18",
    ),
    Platform.GPU: PlatformInputs(
        source_prefix="s3://marin-us-east-08a/marin/snowflake-contam/lce-262k/d{width}",
        leak_prefix="s3://marin-us-east-08a/marin/experiments/hinted-scaling-laws/contam/leak-olympiadbench-v1",
        stores_manifest=str(Path(__file__).with_name("snowflake_sft_stores_cw.json")),
        replay_file="replay_snowball_catalog.json",
        tokenizer="s3://marin-us-east-02a/marin/grug_sft/tokenizer/2026.09.18",
    ),
}
GPU_ATTENTION = "gpu_fa4_cute"


class Arm(StrEnum):
    CLEAN = "clean"
    NUM25 = "num25"
    NUM50 = "num50"
    NUM75 = "num75"
    NUM100 = "num100"
    TOT1X = "tot1x"
    TOT4X = "tot4x"
    TOT16X = "tot16x"


def contamination(arm: Arm, leak_prefix: str) -> SftContamination | None:
    if arm == Arm.CLEAN:
        return None
    if arm.value.startswith("num"):
        return SftContamination(number_corruption=int(arm.value[3:]) / 100)
    leak = {Arm.TOT1X: "leak1", Arm.TOT4X: "leak4", Arm.TOT16X: "leak16"}[arm]
    return SftContamination(leak_url=f"{leak_prefix}/{leak}.jsonl", leak_tokens=LEAK_TOKENS[leak])


class GpuNode(StrEnum):
    """GPU node shape for the CoreWeave runs."""

    # Eight 80 GB GPUs per node.
    H100 = "H100"
    # Four GPUs per node with roughly twice an H100's memory each.
    GB200 = "GB200"


def platform_resources(
    platform: Platform, *, tpu_type: str, preemptible: bool, gpu_nodes: int, gpu_node: GpuNode = GpuNode.H100
) -> ResourceConfig:
    if platform == Platform.TPU:
        return ResourceConfig.with_tpu(tpu_type, zone="us-central2-b", preemptible=preemptible)
    if gpu_node == GpuNode.GB200:
        return ResourceConfig.with_gpu("GB200", count=4, cpu=120, ram="890g", disk="1t", replicas=gpu_nodes)
    return ResourceConfig.with_gpu("H100", count=8, cpu=32, ram="600g", disk="900g", replicas=gpu_nodes)


def arm_step(
    width: int,
    arm: Arm,
    *,
    platform: Platform,
    step_fraction: float,
    version: str,
    resources: ResourceConfig,
    context_axis_size: int,
    expert_axis_size: int = 1,
    batch_tokens: int = DEFAULT_BATCH_TOKENS,
) -> ArtifactStep:
    inputs = PLATFORM_INPUTS[platform]
    rung = dataclasses.replace(OVERTRAINED_RUNGS[width], namespace=NAMESPACE)
    lce = next(p for p in stage_plans(rung) if p.stage == Stage.LCE_262K)
    sft = next(p for p in stage_plans(rung, batch_tokens) if p.stage == Stage.SFT)
    # The SFT stage starts where the released lce-262k checkpoint ends, whatever batch size the plan uses.
    plan = dataclasses.replace(sft, start_step=lce.end_step, steps=max(1, round(sft.steps * step_fraction)))
    source = ArtifactStep.adopt(
        f"users/held/snowball-overtrained/d{width}/lce-262k",
        SOURCE_VERSION,
        inputs.source_prefix.format(width=width),
        kind=Artifact,
    )
    return stage_step(
        rung,
        plan,
        source,
        source_step=lce.end_step,
        version=version,
        resources=resources,
        context_axis_size=context_axis_size,
        model_axis_size=1,
        stores_manifest=inputs.stores_manifest,
        contamination=contamination(arm, inputs.leak_prefix),
        arm=arm.value,
        wandb_project=WANDB_PROJECT,
        replay_file=inputs.replay_file,
        attention_implementation=GPU_ATTENTION if platform == Platform.GPU else None,
        expert_axis_size=expert_axis_size,
    )


def main() -> None:
    configure_logging(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=OVERTRAINED_RUNGS, required=True)
    parser.add_argument("--arm", type=Arm, choices=list(Arm), required=True)
    parser.add_argument("--step-fraction", type=float, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--platform", type=Platform, choices=list(Platform), required=True)
    parser.add_argument("--tpu-type", default="v4-32")
    parser.add_argument("--preemptible", action="store_true", help="Use preemptible TPU capacity")
    # Two 8-GPU nodes give Will's 16-device v4-32 mesh: context 4, data 4 (the 4-sequence batch).
    parser.add_argument("--gpu-nodes", type=int, default=2)
    # Will ran context 4 on v4-32 (data 4 = the 4-sequence batch); larger slices need a larger context axis.
    parser.add_argument("--context-axis-size", type=int, default=4)
    # Expert parallelism shards the 256 experts (Will ran 1: every device holds all of them). The batch spans
    # data x expert, so with the 4-sequence batch data x expert must divide 4.
    parser.add_argument("--expert-axis-size", type=int, default=1)
    # Diagnostics only: a smaller batch (multiple of 262144 tokens) to fit smaller slices.
    parser.add_argument("--batch-tokens", type=int, default=DEFAULT_BATCH_TOKENS)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    inputs = PLATFORM_INPUTS[args.platform]
    # The store records and the data config compare against and load this tokenizer.
    special_token_lr.TOKENIZER = inputs.tokenizer
    rung = OVERTRAINED_RUNGS[args.width]
    sft = stage_plans(rung)[-1]
    steps = max(1, round(sft.steps * args.step_fraction))
    print(
        json.dumps(
            {
                "width": args.width,
                "arm": args.arm,
                "platform": args.platform,
                "contamination": dataclasses.asdict(c) if (c := contamination(args.arm, inputs.leak_prefix)) else None,
                "full_sft_steps": sft.steps,
                "steps": steps,
                "start_step": sft.start_step,
                "end_step": sft.start_step + steps,
                "tokens": steps * sft.batch * sft.context,
                "learning_rate": sft.learning_rate,
            },
            indent=2,
        )
    )
    tokenizer = load_tokenizer(inputs.tokenizer)
    anchors = tuple(tuple(tokenizer.encode(text, add_special_tokens=False)) for _, text in ANCHORS)
    if anchors != EXPECTED_ANCHOR_IDS:
        raise ValueError(f"Tokenizer semantic anchors changed: {anchors}")
    handle = arm_step(
        args.width,
        args.arm,
        platform=args.platform,
        step_fraction=args.step_fraction,
        version=args.version,
        resources=platform_resources(
            args.platform, tpu_type=args.tpu_type, preemptible=args.preemptible, gpu_nodes=args.gpu_nodes
        ),
        context_axis_size=args.context_axis_size,
        expert_axis_size=args.expert_axis_size,
        batch_tokens=args.batch_tokens,
    )
    handle.lower()
    logger.info("Validated %s: %s", handle.name, handle.fingerprint())
    if args.run:
        run(handle, max_concurrent=1)


if __name__ == "__main__":
    main()
