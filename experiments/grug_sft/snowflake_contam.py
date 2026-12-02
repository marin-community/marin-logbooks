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
from enum import StrEnum

from fray.types import ResourceConfig
from levanter.compat.hf_checkpoints import load_tokenizer
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run
from rigging.log_setup import configure_logging

from experiments.grug_sft.ladder import (
    DEFAULT_BATCH_TOKENS,
    OVERTRAINED_RUNGS,
    STORE_MANIFEST,
    SftContamination,
    Stage,
    stage_plans,
    stage_step,
)
from experiments.grug_sft.special_token_lr import ANCHORS, EXPECTED_ANCHOR_IDS, TOKENIZER

logger = logging.getLogger(__name__)
SOURCE_VERSION = "2026.10.19.2"
NAMESPACE = "users/dml/snowflake-contam"
WANDB_PROJECT = "snowflake-contam"
LEAK_PREFIX = "gs://marin-us-central2/users/dml/snowflake-contam/leak-olympiadbench-v1"
# Tokens per leak file with the 2026.09.18 SFT tokenizer, including EOS; one copy is 655 documents.
LEAK_TOKENS = {"leak1": 354_329, "leak4": 1_417_316, "leak16": 5_669_264}


class Arm(StrEnum):
    CLEAN = "clean"
    NUM25 = "num25"
    NUM50 = "num50"
    NUM75 = "num75"
    NUM100 = "num100"
    TOT1X = "tot1x"
    TOT4X = "tot4x"
    TOT16X = "tot16x"


def contamination(arm: Arm) -> SftContamination | None:
    if arm == Arm.CLEAN:
        return None
    if arm.value.startswith("num"):
        return SftContamination(number_corruption=int(arm.value[3:]) / 100)
    leak = {Arm.TOT1X: "leak1", Arm.TOT4X: "leak4", Arm.TOT16X: "leak16"}[arm]
    return SftContamination(leak_url=f"{LEAK_PREFIX}/{leak}.jsonl", leak_tokens=LEAK_TOKENS[leak])


def arm_step(
    width: int,
    arm: Arm,
    *,
    step_fraction: float,
    version: str,
    tpu_type: str,
    preemptible: bool,
    context_axis_size: int,
    batch_tokens: int = DEFAULT_BATCH_TOKENS,
) -> ArtifactStep:
    rung = dataclasses.replace(OVERTRAINED_RUNGS[width], namespace=NAMESPACE)
    lce = next(p for p in stage_plans(rung) if p.stage == Stage.LCE_262K)
    sft = next(p for p in stage_plans(rung, batch_tokens) if p.stage == Stage.SFT)
    # The SFT stage starts where the released lce-262k checkpoint ends, whatever batch size the plan uses.
    plan = dataclasses.replace(sft, start_step=lce.end_step, steps=max(1, round(sft.steps * step_fraction)))
    source = ArtifactStep.adopt(
        f"users/held/snowball-overtrained/d{width}/lce-262k",
        SOURCE_VERSION,
        f"gs://marin-us-central2/users/held/snowball-overtrained/d{width}/lce-262k/{SOURCE_VERSION}",
        kind=Artifact,
    )
    return stage_step(
        rung,
        plan,
        source,
        source_step=lce.end_step,
        version=version,
        resources=ResourceConfig.with_tpu(tpu_type, zone="us-central2-b", preemptible=preemptible),
        context_axis_size=context_axis_size,
        model_axis_size=1,
        stores_manifest=STORE_MANIFEST,
        contamination=contamination(arm),
        arm=arm.value,
        wandb_project=WANDB_PROJECT,
    )


def main() -> None:
    configure_logging(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=OVERTRAINED_RUNGS, required=True)
    parser.add_argument("--arm", type=Arm, choices=list(Arm), required=True)
    parser.add_argument("--step-fraction", type=float, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--tpu-type", default="v4-32")
    parser.add_argument("--preemptible", action="store_true", help="Use preemptible TPU capacity")
    # Will ran context 4 on v4-32 (data 4 = the 4-sequence batch); larger slices need a larger context axis.
    parser.add_argument("--context-axis-size", type=int, default=4)
    # Diagnostics only: a smaller batch (multiple of 262144 tokens) to fit smaller slices.
    parser.add_argument("--batch-tokens", type=int, default=DEFAULT_BATCH_TOKENS)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    rung = OVERTRAINED_RUNGS[args.width]
    sft = stage_plans(rung)[-1]
    steps = max(1, round(sft.steps * args.step_fraction))
    print(
        json.dumps(
            {
                "width": args.width,
                "arm": args.arm,
                "contamination": dataclasses.asdict(c) if (c := contamination(args.arm)) else None,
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
    tokenizer = load_tokenizer(TOKENIZER)
    anchors = tuple(tuple(tokenizer.encode(text, add_special_tokens=False)) for _, text in ANCHORS)
    if anchors != EXPECTED_ANCHOR_IDS:
        raise ValueError(f"Tokenizer semantic anchors changed: {anchors}")
    handle = arm_step(
        args.width,
        args.arm,
        step_fraction=args.step_fraction,
        version=args.version,
        tpu_type=args.tpu_type,
        preemptible=args.preemptible,
        context_axis_size=args.context_axis_size,
        batch_tokens=args.batch_tokens,
    )
    handle.lower()
    logger.info("Validated %s: %s", handle.name, handle.fingerprint())
    if args.run:
        run(handle, max_concurrent=1)


if __name__ == "__main__":
    main()
