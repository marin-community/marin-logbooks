# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ablate the rebuilt PivotRL teacher trajectories in the Snowflake SFT stage (marin#12857).

Both arms rerun the Snowflake SFT stage from the released lce-262k checkpoint for 240 updates of four
262,144-token sequences, with the stage's recipe and schedule shape:

- ``control``: the 10.05 SFT mix with its replay.
- ``pivot50``: half the sequences from the same mix, half from the pivot trajectories.

The baseline mix is apportioned over 480 sequences with whole per-component counts. ``pivot50`` draws
those counts and ``control`` draws twice them, so the baseline composition is identical in both arms.
480 pivot sequences are 98% of the pivot file's packed sequences, read once.
"""

import argparse
import dataclasses
import json
import logging
import os
from enum import StrEnum
from pathlib import Path

import numpy as np
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.data.text.datasets import DatasetComponent, DatasetComponentBase, LmDataConfig, UrlDatasetSourceConfig
from levanter.data.text.formats import TextLmDatasetFormat
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.grug_sft import special_token_lr
from experiments.grug_sft.ladder import (
    OVERTRAINED_RUNGS,
    SFT_FRACTION,
    Stage,
    StagePlan,
    heuristic_optimizer_config,
    optimizer_config,
    stage_plans,
    stage_step,
)
from experiments.grug_sft.snowflake_contam import (
    GPU_ATTENTION,
    PLATFORM_INPUTS,
    SOURCE_VERSION,
    Platform,
    PlatformInputs,
    platform_resources,
)
from experiments.grug_sft.special_token_full_ab_grouped import MIX_PATH
from experiments.grug_sft.special_token_lr import (
    ANCHORS,
    EXPECTED_ANCHOR_IDS,
    _sft_components,
    _store_info,
    replay_components,
)

logger = logging.getLogger(__name__)
# Run ids and output paths start with this. Runs launched before 2026-12-09 used users/dml/pivot-ablation.
NAMESPACE = "users/dml/snowflake-lr-sweep"
WANDB_PROJECT = "pivot-ablation"
WIDTH = 768
STEPS = 240
PIVOT_COMPONENT = "pivot/teacher-trajectories"
# 7,154 documents, 121,396,524 tokens with the 2026.09.18 SFT tokenizer; they pack into about 488 sequences.
PIVOT_URL = "s3://marin-us-east-02a/experiments/pivot-sft/2026-12-04/pivot.jsonl"
# Mixture weights are normalized and truncated to whole counts per block, with the remainder given to the
# largest component. This offset keeps every other component's product just above its whole count.
COUNT_EPSILON = 1e-6


# The CoreWeave hub mounts each task's minted storage keys here. This branch's Iris client predates secret
# forwarding, so child jobs receive them only through the parent's job environment.
SECRETS_DIR = Path("/run/rigging/secrets")
STORAGE_SECRET_NAMES = ("CW_KEY_ID", "CW_KEY_SECRET")


def forward_storage_secrets_to_children() -> None:
    """Add this task's mounted CoreWeave keys to the job environment that child jobs inherit."""
    if not all((SECRETS_DIR / name).is_file() for name in STORAGE_SECRET_NAMES):
        return
    job_env = json.loads(os.environ.get("IRIS_JOB_ENV") or "{}")
    for name in STORAGE_SECRET_NAMES:
        job_env[name] = (SECRETS_DIR / name).read_text().strip()
    os.environ["IRIS_JOB_ENV"] = json.dumps(job_env)
    logger.info("Forwarding mounted storage keys to child jobs")


class Arm(StrEnum):
    CONTROL = "control"
    PIVOT50 = "pivot50"


class Recipe(StrEnum):
    """SFT optimizer recipe.

    ``lce-warm``: the Snowflake stage recipe; full restore of the lce-262k optimizer state, muonh expert banks,
    stable LR with linear decay over the last 10% of updates, about 20% replay.
    ``cold-bank-adam``: the Snowball recipe of marin#11858 (arm P3); fresh optimizer state over the lce-262k
    weights, routed expert banks on Adam, one LR for every group, linear decay to 0.1x over all updates, global
    gradient clip 1.0, 10% replay.
    ``mochi-aligned``: ``lce-warm`` with the settings Mochi's hero SFT used: global gradient clip 1.0 and the
    rung's own Adam beta1/epsilon (the constants its restored optimizer state was built with) instead of
    Snowball's. LRs are set per group: Muon as a fraction of the rung's peak pretraining Muon LR, Adam as a
    ratio to the Muon LR.
    """

    LCE_WARM = "lce-warm"
    COLD_BANK_ADAM = "cold-bank-adam"
    MOCHI_ALIGNED = "mochi-aligned"
    # mochi-aligned without the global clip, which runs Snowflake d1024 out of memory on one node.
    MOCHI_ALIGNED_NO_CLIP = "mochi-aligned-noclip"


COLD_BANK_ADAM_SFT_FRACTION = 0.9
COLD_BANK_ADAM_GRAD_NORM = 1.0
MOCHI_GRAD_NORM = 1.0
# Overtrained rungs record their final pretraining LR as 5% of peak.
PRETRAIN_FINAL_LR_RATIO = 0.05


def baseline_counts(
    inputs: PlatformInputs, sequences: int, sft_fraction: float
) -> tuple[dict[str, DatasetComponentBase], dict[str, int]]:
    """Apportion ``sequences`` draws over the 10.05 SFT mix and its replay by largest remainder."""
    stores = {
        name: _store_info(name, record)
        for name, record in json.loads(StoragePath(inputs.stores_manifest).read_text()).items()
    }
    allocations = json.loads(MIX_PATH.read_text())["allocations_tokens"]
    components, weights = _sft_components(stores, allocations, sft_fraction=sft_fraction, block_size=sequences)
    replay, replay_weights = replay_components(sft_fraction, sequences, inputs.replay_file)
    components.update(replay)
    weights.update(replay_weights)
    total = sum(weights.values())
    targets = {name: weight / total * sequences for name, weight in weights.items()}
    counts = {name: int(target) for name, target in targets.items()}
    by_remainder = sorted(targets, key=lambda name: targets[name] % 1, reverse=True)
    for name in by_remainder[: sequences - sum(counts.values())]:
        counts[name] += 1
    assert sum(counts.values()) == sequences and all(count > 0 for count in counts.values())
    return components, counts


def exact_weights(counts: dict[str, int]) -> dict[str, float]:
    """Weights that Levanter's mixture turns into exactly ``counts`` draws per block."""
    block_size = sum(counts.values())
    largest = max(counts, key=counts.__getitem__)
    weights = {name: count + COUNT_EPSILON for name, count in counts.items()}
    weights[largest] = counts[largest] - COUNT_EPSILON * (len(counts) - 1)
    # Mirror MixtureDataset._compute_expected_counts_per_block.
    names = list(weights)
    total = sum(weights.values())
    planned = np.zeros(len(names), dtype=np.int32)
    for index, name in enumerate(names):
        planned[index] = weights[name] / total * block_size
    planned[np.argmax(planned)] += block_size - planned.sum()
    if dict(zip(names, planned.tolist(), strict=True)) != counts:
        raise ValueError("Mixture rounding does not reproduce the planned per-component counts")
    return weights


def data_config(
    arm: Arm, inputs: PlatformInputs, plan: StagePlan, run_id: str, pivot_url: str, sft_fraction: float
) -> LmDataConfig:
    block_size = plan.steps * plan.batch
    components, counts = baseline_counts(inputs, block_size // 2, sft_fraction)
    if arm == Arm.CONTROL:
        counts = {name: 2 * count for name, count in counts.items()}
    else:
        counts[PIVOT_COMPONENT] = block_size // 2
        components[PIVOT_COMPONENT] = DatasetComponent(
            source=UrlDatasetSourceConfig(train_urls=[pivot_url]),
            cache_dir=f"{pivot_url.rsplit('/', 1)[0]}/cache/{run_id}",
            format=TextLmDatasetFormat(),
            pack=plan.context,
        )
    logger.info("Per-component sequence counts for %s: %s", arm, json.dumps(counts, sort_keys=True))
    return LmDataConfig(
        tokenizer=special_token_lr.TOKENIZER,
        components=components,
        train_weights=exact_weights(counts),
        # Only the pivot component has a source; every other component has a prebuilt cache.
        auto_build_caches=arm == Arm.PIVOT50,
        shuffle=True,
        block_cross_document_attention=True,
        mixture_block_size=block_size,
    )


def arm_step(
    arm: Arm,
    *,
    platform: Platform,
    version: str,
    gpu_nodes: int,
    context_axis_size: int,
    expert_axis_size: int,
    seed: int,
    width: int = WIDTH,
    steps: int = STEPS,
    pivot_url: str = PIVOT_URL,
    tag: str = "",
    recipe: Recipe = Recipe.LCE_WARM,
    learning_rate: float | None = None,
    muon_peak_fraction: float | None = None,
    adam_muon_ratio: float | None = None,
    wandb_project: str = WANDB_PROJECT,
) -> ArtifactStep:
    inputs = PLATFORM_INPUTS[platform]
    rung = dataclasses.replace(OVERTRAINED_RUNGS[width], namespace=NAMESPACE)
    plans = stage_plans(rung)
    lce = next(plan for plan in plans if plan.stage == Stage.LCE_262K)
    sft = next(plan for plan in plans if plan.stage == Stage.SFT)
    plan = dataclasses.replace(sft, start_step=lce.end_step, steps=steps)
    if learning_rate is not None:
        plan = dataclasses.replace(plan, learning_rate=learning_rate, adam_lr=learning_rate)
        tag = f"{tag}-lr{learning_rate:g}"
    optimizer = None
    sft_fraction = SFT_FRACTION
    if recipe == Recipe.COLD_BANK_ADAM:
        if learning_rate is None:
            raise ValueError("The cold-bank-adam recipe needs an explicit learning rate")
        # A weights-only start restarts the step counter, so the run's own steps begin at 0.
        plan = dataclasses.replace(plan, start_step=0)
        optimizer = dataclasses.replace(
            optimizer_config(rung, plan),
            decay=plan.steps,
            expert_banks_to_adam=True,
            global_grad_norm=COLD_BANK_ADAM_GRAD_NORM,
        )
        sft_fraction = COLD_BANK_ADAM_SFT_FRACTION
        tag = f"-{recipe.value}{tag}"
    if recipe in (Recipe.MOCHI_ALIGNED, Recipe.MOCHI_ALIGNED_NO_CLIP):
        if learning_rate is not None or muon_peak_fraction is None or adam_muon_ratio is None:
            raise ValueError("mochi-aligned takes --muon-peak-fraction and --adam-muon-ratio, not --learning-rate")
        muon_lr = muon_peak_fraction * rung.final_learning_rate / PRETRAIN_FINAL_LR_RATIO
        plan = dataclasses.replace(plan, learning_rate=muon_lr, adam_lr=adam_muon_ratio * muon_lr)
        # The restored optimizer state was built by the lce-262k stage, so take its constants.
        constants = heuristic_optimizer_config(rung, lce)
        optimizer = dataclasses.replace(
            optimizer_config(rung, plan),
            beta1=constants.beta1,
            beta2=constants.beta2,
            epsilon=constants.epsilon,
            global_grad_norm=MOCHI_GRAD_NORM if recipe == Recipe.MOCHI_ALIGNED else None,
        )
        tag = f"-{recipe.value}{tag}-mf{muon_peak_fraction:g}-ar{adam_muon_ratio:.3g}"
    elif muon_peak_fraction is not None or adam_muon_ratio is not None:
        raise ValueError("--muon-peak-fraction and --adam-muon-ratio apply only to the mochi-aligned recipes")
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
        resources=platform_resources(platform, tpu_type="v4-32", preemptible=False, gpu_nodes=gpu_nodes),
        context_axis_size=context_axis_size,
        model_axis_size=1,
        stores_manifest=inputs.stores_manifest,
        # Seed 0 keeps the original arm names; other seeds change data order and draws.
        arm=f"{arm.value}{tag}" if seed == 0 else f"{arm.value}{tag}-seed{seed}",
        wandb_project=wandb_project,
        replay_file=inputs.replay_file,
        attention_implementation=GPU_ATTENTION if platform == Platform.GPU else None,
        expert_axis_size=expert_axis_size,
        sft_data_config=lambda stage_plan, run_id: data_config(
            arm, inputs, stage_plan, run_id, pivot_url, sft_fraction
        ),
        seed=seed,
        optimizer=optimizer,
        sft_weights_only_init=recipe == Recipe.COLD_BANK_ADAM,
    )


def main() -> None:
    configure_logging(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", type=Arm, choices=list(Arm), required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--platform", type=Platform, choices=list(Platform), default=Platform.GPU)
    # The layout the d768 contamination arms ran on Reno: one 8-GPU node, context 2, expert 4.
    parser.add_argument("--gpu-nodes", type=int, default=1)
    parser.add_argument("--context-axis-size", type=int, default=2)
    parser.add_argument("--expert-axis-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, choices=OVERTRAINED_RUNGS, default=WIDTH)
    # Half of steps x 4 sequences must not exceed the pivot file's packed sequences.
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--pivot-url", default=PIVOT_URL)
    parser.add_argument("--tag", default="", help="Suffix for the arm name, to keep variants' outputs apart.")
    parser.add_argument("--recipe", type=Recipe, choices=list(Recipe), default=Recipe.LCE_WARM)
    # Sets every optimizer group's peak LR and adds "-lr{value}" to the arm name; default is the rung's stage LR.
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--muon-peak-fraction", type=float, default=None, help="Muon LR / peak pretraining Muon LR.")
    parser.add_argument("--adam-muon-ratio", type=float, default=None, help="Adam LR / Muon LR.")
    parser.add_argument("--wandb-project", default=WANDB_PROJECT)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    inputs = PLATFORM_INPUTS[args.platform]
    # The store records and the data config compare against and load this tokenizer.
    special_token_lr.TOKENIZER = inputs.tokenizer
    tokenizer = load_tokenizer(inputs.tokenizer)
    anchors = tuple(tuple(tokenizer.encode(text, add_special_tokens=False)) for _, text in ANCHORS)
    if anchors != EXPECTED_ANCHOR_IDS:
        raise ValueError(f"Tokenizer semantic anchors changed: {anchors}")
    handle = arm_step(
        args.arm,
        platform=args.platform,
        version=args.version,
        gpu_nodes=args.gpu_nodes,
        context_axis_size=args.context_axis_size,
        expert_axis_size=args.expert_axis_size,
        seed=args.seed,
        width=args.width,
        steps=args.steps,
        pivot_url=args.pivot_url,
        tag=args.tag,
        recipe=args.recipe,
        learning_rate=args.learning_rate,
        muon_peak_fraction=args.muon_peak_fraction,
        adam_muon_ratio=args.adam_muon_ratio,
        wandb_project=args.wandb_project,
    )
    handle.lower()
    logger.info("Validated %s: %s", handle.name, handle.fingerprint())
    if args.run:
        forward_storage_secrets_to_children()
        run(handle, max_concurrent=1)


if __name__ == "__main__":
    main()
