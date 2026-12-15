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

``--data-draw snowball-pilot`` instead gives a cold ``control`` run the data config of a Snowball one-hour pilot,
so the run reads the pilot's rows in the pilot's order (marin-logbooks#125).
"""

import argparse
import dataclasses
import json
import logging
from enum import StrEnum
from pathlib import Path

import draccus
import numpy as np
import yaml
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.data.text.datasets import DatasetComponent, DatasetComponentBase, LmDataConfig, UrlDatasetSourceConfig
from levanter.data.text.formats import TextLmDatasetFormat
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, run
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.grug_sft import special_token_lr
from experiments.grug_sft.cold_optimizer import BankOptimizer, OptimizerFamily, bank_ablation_config
from experiments.grug_sft.ladder import (
    OVERTRAINED_RUNGS,
    SFT_FRACTION,
    ParamDtype,
    Rung,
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
    GpuNode,
    Platform,
    PlatformInputs,
    platform_resources,
)
from experiments.grug_sft.special_token_full_ab_grouped import MIX_PATH
from experiments.grug_sft.special_token_lr import (
    ANCHORS,
    CONTEXT,
    EXPECTED_ANCHOR_IDS,
    MIXTURE_BLOCK_SIZE,
    PRETRAIN_COMPONENT_PREFIX,
    _sft_components,
    _store_info,
    replay_components,
)
from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

logger = logging.getLogger(__name__)
# Run ids and output paths start with this. Runs launched before 2026-12-09 used users/dml/pivot-ablation.
NAMESPACE = "users/dml/snowflake-lr-sweep"
WANDB_PROJECT = "pivot-ablation"
WIDTH = 768
STEPS = 240
PIVOT_COMPONENT = "pivot/teacher-trajectories"
# 7,154 documents, 121,396,524 tokens with the 2026.09.18 SFT tokenizer; they pack into about 488 sequences.
PIVOT_URL = "s3://marin-us-east-02a/experiments/pivot-sft/2026-12-04/pivot.jsonl"


# The data config of the Snowball one-hour pilots (marin#11783): the 10.05 SFT catalog and, per replay share,
# each source's slots in the pilots' 64,000-slot mixture block.
PILOT_CATALOG = Path(__file__).parents[1] / "post_training" / "snowball_sft_data"
PILOT_SLOTS_PATH = Path(__file__).with_name("snowball_pilot_slots.json")


class Arm(StrEnum):
    CONTROL = "control"
    PIVOT50 = "pivot50"


class DataDraw(StrEnum):
    """How a run picks its rows."""

    APPORTIONED = "apportioned"
    """Whole per-source counts over the run's own rows, in a block the size of the run."""
    SNOWBALL_PILOT = "snowball-pilot"
    """The Snowball pilots' catalog, weights and block, read from slot 0 with the run's seed."""


class Recipe(StrEnum):
    """SFT optimizer recipe.

    ``lce-warm``: the Snowflake stage recipe; full restore of the lce-262k optimizer state, muonh expert banks,
    stable LR with linear decay over the last 10% of updates, about 20% replay.
    ``cold``: the Snowball cold-start family of marin#11783, marin#11858 and marin#12610; fresh optimizer state
    over the lce-262k weights, constant learning rate, global gradient clip 1.0. ``ColdStart``
    holds what its arms vary.
    ``cold-bank-adam``: ``cold`` with the routed expert banks on Adam, one LR for every group and 10% replay
    (marin#11858 arm P3).
    ``mochi-aligned``: ``lce-warm`` with the settings Mochi's hero SFT used: global gradient clip 1.0 and the
    rung's own Adam beta1/epsilon (the constants its restored optimizer state was built with) instead of
    Snowball's. LRs are set per group: Muon as a fraction of the rung's peak pretraining Muon LR, Adam as a
    ratio to the Muon LR.
    """

    LCE_WARM = "lce-warm"
    COLD = "cold"
    COLD_BANK_ADAM = "cold-bank-adam"
    MOCHI_ALIGNED = "mochi-aligned"
    # mochi-aligned without the global clip, which runs Snowflake d1024 out of memory on one node.
    MOCHI_ALIGNED_NO_CLIP = "mochi-aligned-noclip"


COLD_BANK_ADAM_REPLAY_FRACTION = 0.1
COLD_GRAD_NORM = 1.0
MOCHI_GRAD_NORM = 1.0
# Overtrained rungs record their final pretraining LR as 5% of peak.
PRETRAIN_FINAL_LR_RATIO = 0.05


@dataclasses.dataclass(frozen=True)
class ColdStart:
    """What a cold-start arm varies.

    ``learning_rate`` is the peak rate of the Adam group; the MuonH group and the AdamH output projection run at
    ``muonh_lr_multiplier`` times it. The banks run at ``bank_lr_multiplier`` times the rate of their rule's group.
    """

    learning_rate: float
    bank_optimizer: BankOptimizer
    replay_fraction: float
    muonh_lr_multiplier: float = 1.0
    bank_lr_multiplier: float = 1.0
    family: OptimizerFamily = OptimizerFamily.GROUPED
    param_dtype: ParamDtype = ParamDtype.FLOAT32
    global_grad_norm: float | None = COLD_GRAD_NORM
    """Global gradient-norm clip; None trains unclipped."""

    def __post_init__(self):
        if not 0.0 <= self.replay_fraction < 1.0:
            raise ValueError(f"Replay fraction {self.replay_fraction} is outside [0, 1)")
        if self.family == OptimizerFamily.ADAM and self.muonh_lr_multiplier != 1.0:
            raise ValueError("The adam family has no MuonH group to scale")

    @property
    def muonh_lr(self) -> float:
        return self.learning_rate * self.muonh_lr_multiplier

    @property
    def label(self) -> str:
        """Names every setting, so no two cold starts share an arm name."""
        parts = ["alladam" if self.family == OptimizerFamily.ADAM else f"b{self.bank_optimizer.value}"]
        if self.bank_lr_multiplier != 1.0:
            parts.append(f"bx{self.bank_lr_multiplier:g}")
        if self.muonh_lr_multiplier != 1.0:
            parts.append(f"mx{self.muonh_lr_multiplier:g}")
        parts.append(f"rp{self.replay_fraction:g}")
        if self.param_dtype != ParamDtype.FLOAT32:
            parts.append(self.param_dtype.value)
        if self.global_grad_norm != COLD_GRAD_NORM:
            parts.append("noclip" if self.global_grad_norm is None else f"clip{self.global_grad_norm:g}")
        return "-".join(parts)


def cold_optimizer_config(rung: Rung, plan: StagePlan, cold: ColdStart) -> GrugMoeMuonHConfig:
    # Snowball's cold starts stopped at 150 or 500 updates of a 4,750-update schedule whose decay covered the last
    # 475, so their learning rate never left its peak.
    base = dataclasses.replace(optimizer_config(rung, plan), decay=0, global_grad_norm=cold.global_grad_norm)
    return bank_ablation_config(
        base,
        bank_optimizer=cold.bank_optimizer,
        bank_lr_multiplier=cold.bank_lr_multiplier,
        family=cold.family,
    )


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
    if sft_fraction < 1.0:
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
    """Weights that Levanter's mixture turns into exactly ``counts`` draws per block.

    Levanter keeps an allocation that lands on a whole number, so each component's count over the block is its weight.
    """
    block_size = sum(counts.values())
    weights = {name: count / block_size for name, count in counts.items()}
    # Mirror MixtureDataset._compute_expected_counts_per_block.
    expected = np.array([weight * block_size for weight in weights.values()])
    nearest = np.rint(expected)
    reproduced = dict(zip(weights, nearest.astype(int).tolist(), strict=True))
    if not np.allclose(expected, nearest, rtol=0, atol=1e-9) or reproduced != counts:
        raise ValueError("Mixture rounding does not reproduce the planned per-component counts")
    return weights


def snowball_pilot_data_config(replay_fraction: float, tokenizer: str) -> LmDataConfig:
    """The data config of a Snowball one-hour pilot at this replay share.

    A run with a pilot's seed then reads the pilot's rows in the pilot's order. The catalog's source order fixes
    both the slot order of the mixture block and each source's shuffle key, and the validation carve-outs fix which
    rows of a source are left for training.
    """
    slots_by_share = json.loads(PILOT_SLOTS_PATH.read_text())
    share = f"{replay_fraction:g}"
    if share not in slots_by_share:
        raise ValueError(f"No Snowball pilot ran at replay share {share}; pilots ran at {sorted(slots_by_share)}")
    slots = slots_by_share[share]
    data = yaml.safe_load((PILOT_CATALOG / "sft-data.yaml").read_text())["data"]
    components = json.loads((PILOT_CATALOG / "sft-components.json").read_text())
    if list(slots) != list(components) or sum(slots.values()) != MIXTURE_BLOCK_SIZE:
        raise ValueError(f"Pilot slots for replay share {share} do not match the catalog's sources and block")
    if data["tokenizer"] != tokenizer or data["mixture_block_size"] != MIXTURE_BLOCK_SIZE:
        raise ValueError("The pilot catalog's tokenizer or mixture block differs from this run's")
    data["components"] = components
    data["train_weights"] = {name: count / MIXTURE_BLOCK_SIZE for name, count in slots.items()}
    config = draccus.decode(LmDataConfig, data)
    if list(config.components) != list(components):
        raise ValueError("Decoding the pilot catalog changed its source order")
    replay_slots = sum(count for name, count in slots.items() if name.startswith(PRETRAIN_COMPONENT_PREFIX))
    logger.info(
        "Snowball pilot draw: replay share %s, %d of %d slots are replay, %d sources",
        share,
        replay_slots,
        MIXTURE_BLOCK_SIZE,
        sum(count > 0 for count in slots.values()),
    )
    return config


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
    replay_rows = sum(count for name, count in counts.items() if name.startswith(PRETRAIN_COMPONENT_PREFIX))
    logger.info("Replay rows: %d of %d (%.2f%%)", replay_rows, block_size, 100 * replay_rows / block_size)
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
    gpu_node: GpuNode,
    context_axis_size: int,
    expert_axis_size: int,
    seed: int,
    width: int = WIDTH,
    steps: int = STEPS,
    sequences_per_update: int | None = None,
    gradient_accumulation_steps: int = 1,
    pivot_url: str = PIVOT_URL,
    tag: str = "",
    recipe: Recipe = Recipe.LCE_WARM,
    learning_rate: float | None = None,
    cold: ColdStart | None = None,
    muon_peak_fraction: float | None = None,
    adam_muon_ratio: float | None = None,
    wandb_project: str = WANDB_PROJECT,
    data_draw: DataDraw = DataDraw.APPORTIONED,
) -> ArtifactStep:
    inputs = PLATFORM_INPUTS[platform]
    rung = dataclasses.replace(OVERTRAINED_RUNGS[width], namespace=NAMESPACE)
    plans = stage_plans(rung)
    lce = next(plan for plan in plans if plan.stage == Stage.LCE_262K)
    sft = next(plan for plan in plans if plan.stage == Stage.SFT)
    plan = dataclasses.replace(sft, start_step=lce.end_step, steps=steps)
    if sequences_per_update is not None:
        # A large run's own update size, where the rung's default is 4 sequences.
        plan = dataclasses.replace(plan, batch=sequences_per_update)
        tag = f"{tag}-b{sequences_per_update}"
    if gradient_accumulation_steps != 1:
        if plan.batch % gradient_accumulation_steps:
            raise ValueError(f"{plan.batch} sequences do not split into {gradient_accumulation_steps} microbatches")
        tag = f"{tag}-ga{gradient_accumulation_steps}"
    if recipe in (Recipe.COLD, Recipe.COLD_BANK_ADAM):
        if cold is None or learning_rate is not None:
            raise ValueError("The cold recipes take their learning rate from the cold start")
        learning_rate = cold.learning_rate
    elif cold is not None:
        raise ValueError("A cold start applies only to the cold recipes")
    if learning_rate is not None:
        plan = dataclasses.replace(plan, learning_rate=learning_rate, adam_lr=learning_rate)
        tag = f"{tag}-lr{learning_rate:g}"
    optimizer = None
    sft_fraction = SFT_FRACTION
    param_dtype = ParamDtype.FLOAT32
    if cold is not None:
        # A weights-only start restarts the step counter, so the run's own steps begin at 0.
        plan = dataclasses.replace(plan, start_step=0, learning_rate=cold.muonh_lr)
        optimizer = cold_optimizer_config(rung, plan, cold)
        sft_fraction = 1.0 - cold.replay_fraction
        param_dtype = cold.param_dtype
        # cold-bank-adam is one fixed cold start, named by its recipe alone.
        tag = f"-{recipe.value}{tag}" if recipe == Recipe.COLD_BANK_ADAM else f"-{recipe.value}-{cold.label}{tag}"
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
    if data_draw == DataDraw.SNOWBALL_PILOT:
        if arm != Arm.CONTROL or cold is None or plan.context != CONTEXT:
            raise ValueError("The Snowball pilot draw is for a cold control run at the pilots' context length")
        replay_fraction = cold.replay_fraction
        tag = f"{tag}-{data_draw.value}"

        def sft_data_config(stage_plan: StagePlan, run_id: str) -> LmDataConfig:
            return snowball_pilot_data_config(replay_fraction, inputs.tokenizer)

    else:

        def sft_data_config(stage_plan: StagePlan, run_id: str) -> LmDataConfig:
            return data_config(arm, inputs, stage_plan, run_id, pivot_url, sft_fraction)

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
        resources=platform_resources(
            platform, tpu_type="v4-32", preemptible=False, gpu_nodes=gpu_nodes, gpu_node=gpu_node
        ),
        context_axis_size=context_axis_size,
        model_axis_size=1,
        stores_manifest=inputs.stores_manifest,
        # Seed 0 keeps the original arm names; other seeds change data order and draws.
        arm=f"{arm.value}{tag}" if seed == 0 else f"{arm.value}{tag}-seed{seed}",
        wandb_project=wandb_project,
        replay_file=inputs.replay_file,
        attention_implementation=GPU_ATTENTION if platform == Platform.GPU else None,
        expert_axis_size=expert_axis_size,
        sft_data_config=sft_data_config,
        seed=seed,
        optimizer=optimizer,
        sft_weights_only_init=cold is not None,
        param_dtype=param_dtype,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )


def cold_start(args: argparse.Namespace) -> ColdStart | None:
    """The cold start the command line selects, or None for a warm recipe."""
    flags = {
        "--bank-optimizer": args.bank_optimizer,
        "--replay-fraction": args.replay_fraction,
        "--bank-lr-multiplier": args.bank_lr_multiplier,
        "--muonh-lr-multiplier": args.muonh_lr_multiplier,
        "--optimizer-family": args.optimizer_family,
        "--param-dtype": args.param_dtype,
        "--global-grad-norm": args.global_grad_norm,
    }
    given = sorted(name for name, value in flags.items() if value is not None)
    if args.recipe != Recipe.COLD:
        if given:
            raise ValueError(f"{', '.join(given)} apply only to the cold recipe")
        if args.recipe != Recipe.COLD_BANK_ADAM:
            return None
        if args.learning_rate is None:
            raise ValueError("The cold-bank-adam recipe needs an explicit learning rate")
        return ColdStart(
            learning_rate=args.learning_rate,
            bank_optimizer=BankOptimizer.ADAM,
            replay_fraction=COLD_BANK_ADAM_REPLAY_FRACTION,
        )
    if args.learning_rate is None or args.bank_optimizer is None or args.replay_fraction is None:
        raise ValueError("The cold recipe needs --learning-rate, --bank-optimizer and --replay-fraction")
    return ColdStart(
        learning_rate=args.learning_rate,
        bank_optimizer=args.bank_optimizer,
        replay_fraction=args.replay_fraction,
        muonh_lr_multiplier=1.0 if args.muonh_lr_multiplier is None else args.muonh_lr_multiplier,
        bank_lr_multiplier=1.0 if args.bank_lr_multiplier is None else args.bank_lr_multiplier,
        family=args.optimizer_family or OptimizerFamily.GROUPED,
        param_dtype=args.param_dtype or ParamDtype.FLOAT32,
        # Zero on the command line means no clip.
        global_grad_norm=COLD_GRAD_NORM if args.global_grad_norm is None else (args.global_grad_norm or None),
    )


def main() -> None:
    configure_logging(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", type=Arm, choices=list(Arm), required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--platform", type=Platform, choices=list(Platform), default=Platform.GPU)
    # The layout the d768 contamination arms ran on Reno: one 8-GPU node, context 2, expert 4.
    parser.add_argument("--gpu-nodes", type=int, default=1)
    parser.add_argument("--gpu-node", type=GpuNode, choices=list(GpuNode), default=GpuNode.H100)
    parser.add_argument("--context-axis-size", type=int, default=2)
    parser.add_argument("--expert-axis-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, choices=OVERTRAINED_RUNGS, default=WIDTH)
    # Half of steps x 4 sequences must not exceed the pivot file's packed sequences.
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--sequences-per-update", type=int, default=None, help="Default: the rung's 4 sequences.")
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Microbatches each update's sequences are split into; their summed gradient makes one update.",
    )
    parser.add_argument("--pivot-url", default=PIVOT_URL)
    parser.add_argument(
        "--data-draw",
        type=DataDraw,
        choices=list(DataDraw),
        default=DataDraw.APPORTIONED,
        help="snowball-pilot reads a Snowball pilot's rows: its catalog, weights and block, with this run's seed.",
    )
    parser.add_argument("--tag", default="", help="Suffix for the arm name, to keep variants' outputs apart.")
    parser.add_argument("--recipe", type=Recipe, choices=list(Recipe), default=Recipe.LCE_WARM)
    # Sets every optimizer group's peak LR and adds "-lr{value}" to the arm name; default is the rung's stage LR.
    # The cold recipe's multipliers scale its groups from this rate.
    parser.add_argument("--learning-rate", type=float, default=None)
    cold_flags = parser.add_argument_group("cold recipe", "Each setting is part of the arm name.")
    cold_flags.add_argument("--bank-optimizer", type=BankOptimizer, choices=list(BankOptimizer), default=None)
    cold_flags.add_argument("--replay-fraction", type=float, default=None, help="Pretraining replay share of rows.")
    cold_flags.add_argument(
        "--bank-lr-multiplier", type=float, default=None, help="Bank LR / the LR of the bank rule's group; default 1."
    )
    cold_flags.add_argument(
        "--muonh-lr-multiplier", type=float, default=None, help="MuonH and AdamH LR / --learning-rate; default 1."
    )
    cold_flags.add_argument(
        "--optimizer-family", type=OptimizerFamily, choices=list(OptimizerFamily), default=None, help="Default grouped."
    )
    cold_flags.add_argument(
        "--param-dtype", type=ParamDtype, choices=list(ParamDtype), default=None, help="Stored dtype; default float32."
    )
    cold_flags.add_argument(
        "--global-grad-norm",
        type=float,
        default=None,
        help=f"Global gradient-norm clip; default {COLD_GRAD_NORM}, 0 for none.",
    )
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
    cold = cold_start(args)
    handle = arm_step(
        args.arm,
        platform=args.platform,
        version=args.version,
        gpu_nodes=args.gpu_nodes,
        gpu_node=args.gpu_node,
        context_axis_size=args.context_axis_size,
        expert_axis_size=args.expert_axis_size,
        seed=args.seed,
        width=args.width,
        steps=args.steps,
        sequences_per_update=args.sequences_per_update,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        pivot_url=args.pivot_url,
        tag=args.tag,
        recipe=args.recipe,
        learning_rate=None if cold is not None else args.learning_rate,
        cold=cold,
        muon_peak_fraction=args.muon_peak_fraction,
        adam_muon_ratio=args.adam_muon_ratio,
        wandb_project=args.wandb_project,
        data_draw=args.data_draw,
    )
    handle.lower()
    logger.info("Validated %s: %s", handle.name, handle.fingerprint())
    if args.run:
        run(handle, max_concurrent=1)


if __name__ == "__main__":
    main()
