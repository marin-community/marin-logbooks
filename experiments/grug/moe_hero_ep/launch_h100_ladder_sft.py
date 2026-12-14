# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""SFT an H100 ladder rung after its 65K LCE phase, scaled down from Mochi's production SFT.

Mochi's SFT (``hero-sft-fullab-step393k-v2``) trained one epoch of the 2026.09.29 SFT stores with 20.35%
long-context replay: 318.8B tokens, 1.77% of its 18.0T pretraining tokens. A rung trains the same share
of its own pretraining tokens (4K schedule plus both LCE phases), so it sees a uniform sample of the SFT
stores rather than a full epoch. Everything else follows Mochi's run:

- learning rate 1% of the rung's peak Muon rate for both Muon and Adam, constant, then a linear decay to
  0.1x over the final tenth, no warmup, no weight decay, optimizer state restored from the checkpoint;
- global gradient-norm clip 1.0, frozen router bias, routed capacity factor 1.625;
- the seven chat special-token LM-head columns reseeded from their anchors, at sqrt(32)x learning rate;
- replay from the first stage of the Harrier long-context mix. The run is split into the fewest equal
  mixture blocks that Levanter accepts (under 2^16 sequences each; one block for most rungs): the replay
  share of a block's sequences is split over the replay components' length buckets by largest remainder,
  and the rest come from the pooled SFT stores, so every block draws exactly those counts;
- the SFT tokenizer.

The rung trains at its 65K context with the LCE batch (64 sequences, 4M tokens per step). The stores
were packed at 262K, so documents longer than 65K keep only their first 65,536 tokens.

Mochi's later SFT recipes changed the optimizer, and the options here reproduce them: a fresh optimizer
state on the checkpoint's weights (``OptimizerState.FRESH``), a linear warmup, an explicit decay length,
the routed expert banks on Adam or at a multiple of the Muon rate, and the 2026.12.08 stores. Its MRCR/ACC
ablation (marin#12772) added rows that train only their final assistant message; ``FinalTurnRows`` adds such
a cache, repacked at the ladder context by ``repack_final_turn_cache.py``.
"""

import dataclasses
import json
import logging
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path

import click
import jmp
from fray.cluster import ResourceConfig
from levanter.callbacks.profiler import ProfilerConfig
from levanter.callbacks.progress_watchdog import ProgressWatchdogConfig
from levanter.callbacks.watch import WatchConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.data.mixture import StopStrategy
from levanter.data.text.datasets import (
    ConcatDatasetComponent,
    DatasetComponent,
    DatasetComponentBase,
    LengthSkewDatasetComponent,
    LmDataConfig,
    UrlDatasetSourceConfig,
    length_bucket_weights,
)
from levanter.data.text.formats import PrebuiltLmDatasetFormat, TextLmDatasetFormat
from levanter.data.text.number_corruption import NumberCorruptionConfig
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from levanter.utils.mesh import MeshConfig
from marin.execution.build_context import resolve_version
from marin.execution.lazy import ArtifactStep, StepContext
from marin.experiment.cli import build_options
from marin.experiment.namespacing import user_namespaced_name
from marin.training.training import checkpoint_resume_paths, temporary_checkpoint_base_path
from rigging.filesystem.storage_path import prefix_join

from experiments.grug.moe_hero_ep.harrier_length_stats import harrier_length_statistics
from experiments.grug.moe_hero_ep.harrier_long_context_mix import harrier_long_context_data_config
from experiments.grug.moe_hero_ep.harrier_mix_2026_08_18 import HARRIER_MIX_2026_08_18_STORE
from experiments.grug.moe_hero_ep.hero_recipe import (
    HERO_MASTER_PARAM_MODE,
    HERO_MAX_GRAD_NORM,
    HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE,
    HERO_TENSORSTORE_CACHE_BYTES,
    HeroThroughputResult,
    validate_model_split,
)
from experiments.grug.moe_hero_ep.heuristic import MoeHeuristic
from experiments.grug.moe_hero_ep.launch_h100_scaling_ladder import (
    GLOBAL_BATCH_SIZE,
    H100_LADDER_SIZES,
    LCE_PHASES,
    MAX_RETRIES_FAILURE,
    MAX_TASK_FAILURES,
    PROCESS_STALL_TIMEOUT,
    RESUME_SAVE_INTERVAL,
    STARTUP_TIMEOUT,
    STEP_TIMEOUT,
    WATCH_INTERVAL,
    _h100_ladder_model,
    _h100_ladder_rung,
    lce_continuation,
)
from experiments.grug.moe_hero_ep.launch_hero_sft import (
    REPLAY_COMPONENT_PREFIX,
    SFT_CAPACITY_FACTOR,
    SFT_DECAY_FRACTION,
    SFT_MIN_LR_RATIO,
    SFT_POOLED_COMPONENT,
    SFT_STORES_MANIFEST,
    SFT_STORES_MANIFEST_2026_12_08,
    SFT_TOKENIZER,
    SFT_WANDB_PROJECT,
    _store_component,
    _stores_tag,
    checkpoint_step,
    load_sft_stores,
    special_token_init,
)
from experiments.grug.moe_hero_ep.launch_scaling_ladder import TOKENS_PER_ACTIVE_PARAM
from experiments.grug.moe_hero_ep.optimizer import BankOptimizer
from experiments.grug.moe_hero_ep.repack_final_turn_cache import CACHE_DIR, INPUT_IDS_KEY, LOSS_WEIGHTS_KEY
from experiments.grug.moe_hero_ep.small_scale_abl_launch import SEQ_LEN, _active_params
from experiments.grug.moe_hero_ep.train import (
    GrugRunConfig,
    GrugTrainerConfig,
    RouterBiasMode,
    TrainingDataMode,
    WatchMode,
    grug_trainer_mesh_config,
    run_grug,
)

logger = logging.getLogger(__name__)

# Mochi's SFT: 968,596 packed 262K-token sequences over 0.7965 of each block, against 18,005,144,633,344 tokens
# of pretraining through its 65K phase (step 390250).
MOCHI_SFT_TOKENS = 968_596 * 262_144 / (1 - 0.2035)
MOCHI_PRETRAINING_TOKENS = 18_005_144_633_344
SFT_TOKEN_SHARE = MOCHI_SFT_TOKENS / MOCHI_PRETRAINING_TOKENS
SFT_REPLAY_FRACTION = 0.2035
# Mochi's SFT rate, 3.2905e-5 for Muon and Adam, was 1% of its peak Muon rate.
SFT_LR_RATIO = 0.01
SFT_SEQ_LEN = LCE_PHASES[-1].seq_len
LEAK_COMPONENT = "contamination/leak"
SFT_STORES_MANIFESTS = {"2026.09.29": SFT_STORES_MANIFEST, "2026.12.08": SFT_STORES_MANIFEST_2026_12_08}
FINAL_TURN_COMPONENT = "sft/final_turn"
# Mochi's v4e MRCR/ACC rows (marin#12772) at the ladder context: 4,049 rows in 1,895 sequences of 65,536 tokens.
MRCR_ACC_V4E_MANIFEST = Path(__file__).with_name("mrcr_acc_v4e_65k_cw.json")
# Mochi's MRCR/ACC run (mochi-sft-684-mrcr-acc, marin#12772) weighted its two v4e components at 1.625% and
# 1.619% of the mixture's draws, beside 20.47% replay.
MOCHI_V4E_SHARE = 0.01625 + 0.01619


class OptimizerState(StrEnum):
    """Where the SFT's optimizer state comes from.

    ``RESTORE`` continues the checkpoint: its moments, and its step count, which the SFT's steps follow.
    ``FRESH`` reads only the checkpoint's weights and pending router bias; moments and the step count start
    at zero, so the SFT's own updates are steps 0 to ``steps``.
    """

    RESTORE = "restore"
    FRESH = "fresh"


@dataclasses.dataclass(frozen=True)
class SftContamination:
    """A controlled corruption of the ladder SFT, for testing what evals detect.

    ``number_corruption`` replaces each number in the SFT stores (not the replay) with probability p.
    ``leak_url`` adds a text component of test documents, weighted so the run reads its ``leak_tokens``
    tokens about once; the file's repeated copies set how often each document is seen.
    """

    number_corruption: float | None = None
    leak_url: str | None = None
    leak_tokens: int | None = None

    def __post_init__(self):
        if (self.leak_url is None) != (self.leak_tokens is None):
            raise ValueError("leak_url and leak_tokens go together")
        if self.number_corruption is None and self.leak_url is None:
            raise ValueError("a contamination needs number_corruption or a leak")


# Levanter packs a mixture block index and dataset id into 32 bits, so a block holds fewer than 2^16 sequences.
MAX_MIXTURE_BLOCK_SIZE = 2**16


@dataclasses.dataclass(frozen=True)
class FinalTurnRows:
    """Pre-packed rows that train only their final assistant message, added to the SFT mixture.

    ``manifest`` is the record ``repack_final_turn_cache.py`` wrote for the cache. ``share`` is the fraction
    of the run's sequences drawn from it; that share comes out of the SFT stores', so replay is unchanged.
    """

    manifest: Path
    share: float

    def __post_init__(self):
        if not 0 < self.share < 1:
            raise ValueError(f"share must be in (0, 1), got {self.share}")

    def component(self) -> DatasetComponent:
        record = json.loads(self.manifest.read_text())
        if record["max_length"] != SFT_SEQ_LEN:
            raise ValueError(f"{self.manifest.name} is packed at {record['max_length']}, expected {SFT_SEQ_LEN}")
        # One cache row is one training sequence, with its own loss weights.
        return DatasetComponent(
            cache_dir=prefix_join(record["path"], CACHE_DIR),
            format=PrebuiltLmDatasetFormat(input_ids_key=INPUT_IDS_KEY, loss_weights_key=LOSS_WEIGHTS_KEY),
            pack=None,
            flat_cache=True,
        )


@dataclasses.dataclass(frozen=True)
class LadderSftPlan:
    schedule_steps: int
    """The rung's 4K schedule length."""
    start_step: int
    steps: int
    batch_size: int

    @property
    def decay_steps(self) -> int:
        return max(2, round(self.steps * SFT_DECAY_FRACTION))

    @property
    def run_sequences(self) -> int:
        return self.steps * self.batch_size

    @property
    def block_sequences(self) -> int:
        """The largest mixture block that divides the run into equal blocks Levanter accepts."""
        blocks = next(
            k for k in range(1, self.run_sequences + 1)
            if self.run_sequences % k == 0 and self.run_sequences // k < MAX_MIXTURE_BLOCK_SIZE
        )  # fmt: skip
        return self.run_sequences // blocks


def ladder_sft_plan(schedule_steps: int, start_step: int) -> LadderSftPlan:
    """The SFT that follows a rung's 65K phase: Mochi's SFT share of the rung's pretraining tokens."""
    tokens_per_step = GLOBAL_BATCH_SIZE * SEQ_LEN
    lce_end = lce_continuation(schedule_steps, len(LCE_PHASES)).stop_step
    if start_step != lce_end:
        raise ValueError(f"SFT starts from the 65K phase's final step {lce_end}, got {start_step}")
    pretraining_tokens = lce_end * tokens_per_step
    steps = max(1, round(SFT_TOKEN_SHARE * pretraining_tokens / tokens_per_step))
    return LadderSftPlan(schedule_steps, start_step, steps, tokens_per_step // SFT_SEQ_LEN)


def replay_sequence_counts(replay_sequences: int, replay_weights: Mapping[str, float]) -> dict[str, int]:
    """Sequences each replay key (a component or one of its length buckets) contributes, where any.

    ``replay_sequences`` are split in proportion to ``replay_weights`` by largest remainder. A short run has
    fewer replay sequences than replay keys, so the smallest keys get none.
    """
    total = sum(replay_weights.values())
    targets = {name: replay_sequences * weight / total for name, weight in replay_weights.items()}
    counts = {name: int(target) for name, target in targets.items()}
    remainder = replay_sequences - sum(counts.values())
    for name in sorted(targets, key=lambda name: (-(targets[name] % 1), name))[:remainder]:
        counts[name] += 1
    return {name: count for name, count in counts.items() if count > 0}


def build_h100_ladder_sft_run(
    *,
    run_id: str,
    size: str,
    initialize_from: str,
    version: str | None = None,
    nodes: int | None = None,
    context_axis_size: int = 1,
    contamination: SftContamination | None = None,
    steps: int | None = None,
    sequences_per_update: int | None = None,
    data_seed: int | None = None,
    lr_multiplier: float = 1.0,
    adam_muon_ratio: float = 1.0,
    replay_fraction: float = SFT_REPLAY_FRACTION,
    optimizer_state: OptimizerState = OptimizerState.RESTORE,
    warmup: int = 0,
    decay_steps: int | None = None,
    bank_optimizer: BankOptimizer = BankOptimizer.MUONH,
    expert_bank_lr_multiplier: float = 1.0,
    stores_manifest: Path = SFT_STORES_MANIFEST,
    final_turn_rows: FinalTurnRows | None = None,
    wandb_project: str = SFT_WANDB_PROJECT,
) -> ArtifactStep[HeroThroughputResult]:
    """SFT ``size`` from ``initialize_from``, its 65K phase's final checkpoint.

    ``nodes`` overrides the rung's 8-GPU node count; the global batch is unchanged. ``context_axis_size``
    splits each sequence over that many GPUs of a node, leaving the rest of the node to the expert axis.
    ``warmup`` is a linear warmup over the SFT's first updates, which needs a fresh optimizer state: a
    restored state is already past the schedule's warmup. ``decay_steps`` is the length of the final linear
    decay to 0.1x, and 0 keeps the rate constant; unset, a restored state decays over the final tenth and a
    fresh one does not decay. ``bank_optimizer`` moves the routed expert banks to Adam, at the Adam rate,
    which also needs a fresh state. ``expert_bank_lr_multiplier`` scales the Muon rate of those banks only.
    """
    rung = _h100_ladder_rung(size)
    if nodes is not None:
        rung = dataclasses.replace(rung, task_count=nodes)
    if context_axis_size <= 0 or rung.gpus_per_task % context_axis_size:
        raise ValueError(f"context_axis_size must divide {rung.gpus_per_task} GPUs per node, got {context_axis_size}")
    expert_axis_size = rung.gpus_per_task // context_axis_size
    batch_shards = rung.global_device_count // context_axis_size
    base_model = _h100_ladder_model(rung)
    schedule_steps = max(1, round(TOKENS_PER_ACTIVE_PARAM * _active_params(base_model) / (GLOBAL_BATCH_SIZE * SEQ_LEN)))
    plan = ladder_sft_plan(schedule_steps, checkpoint_step(initialize_from))
    if steps is not None:
        # A shortened SFT keeps the recipe and schedule shape (marin#12857 data ablations).
        plan = dataclasses.replace(plan, steps=steps)
    if sequences_per_update is not None:
        # Mochi's from-base arms ran 32 sequences an update against the full SFT's 176; a smaller update here
        # keeps that ratio. The learning rate does not follow it: ``lr_multiplier`` carries the large run's rate.
        plan = dataclasses.replace(plan, batch_size=sequences_per_update)
    if plan.batch_size % batch_shards:
        raise ValueError(f"batch {plan.batch_size} must divide {batch_shards} batch shards")
    phase = LCE_PHASES[-1]
    model = dataclasses.replace(
        base_model,
        max_seq_len=phase.seq_len,
        qk_mult=phase.qk_mult,
        capacity_factor=SFT_CAPACITY_FACTOR,
        pooled_transport_capacity_factor=SFT_CAPACITY_FACTOR,
    )
    validate_model_split(model, context_axis_size=context_axis_size, expert_axis_size=expert_axis_size)
    pretrain_optimizer = MoeHeuristic().build_optimizer_config(
        num_train_steps=schedule_steps,
        batch_size=GLOBAL_BATCH_SIZE,
        hidden_dim=model.hidden_dim,
        seq_len=SEQ_LEN,
    )
    if not 0 <= replay_fraction < 1:
        raise ValueError(f"replay_fraction must be in [0, 1), got {replay_fraction}")
    if final_turn_rows is not None and final_turn_rows.share >= 1 - replay_fraction:
        raise ValueError(f"final-turn share {final_turn_rows.share} must be below the SFT share {1 - replay_fraction}")
    if lr_multiplier <= 0:
        raise ValueError(f"lr_multiplier must be positive, got {lr_multiplier}")
    if adam_muon_ratio <= 0:
        raise ValueError(f"adam_muon_ratio must be positive, got {adam_muon_ratio}")
    fresh = optimizer_state == OptimizerState.FRESH
    if warmup < 0 or warmup > plan.steps:
        raise ValueError(f"warmup must be within the {plan.steps} updates, got {warmup}")
    if warmup and not fresh:
        raise ValueError("warmup needs a fresh optimizer state; a restored state is past the schedule's warmup")
    if bank_optimizer != BankOptimizer.MUONH and not fresh:
        raise ValueError(f"banks on {bank_optimizer.value} need a fresh optimizer state; the checkpoint's is Muon's")
    if decay_steps is None:
        decay_steps = 0 if fresh else plan.decay_steps
    if not 0 <= decay_steps <= plan.steps - warmup:
        raise ValueError(f"decay_steps must fit in the {plan.steps - warmup} updates after warmup, got {decay_steps}")
    # A fresh state counts the SFT's updates from zero; a restored one continues the checkpoint's count.
    first_step = 0 if fresh else plan.start_step
    # LR sweeps scale Mochi's recipe rate (1% of the rung's peak Muon rate). Mochi set Adam equal to Muon
    # (adam_muon_ratio=1); pretraining ran Adam at Muon / (13/3).
    sft_lr = lr_multiplier * SFT_LR_RATIO * pretrain_optimizer.learning_rate
    optimizer = dataclasses.replace(
        pretrain_optimizer,
        use_syrk=True,
        learning_rate=sft_lr,
        adam_lr=adam_muon_ratio * sft_lr,
        warmup=warmup,
        decay=decay_steps,
        min_lr_ratio=SFT_MIN_LR_RATIO,
        weight_decay=0.0,
        gate_router_weight_decay=0.0,
        schedule_extension=None,
        bank_optimizer=bank_optimizer,
        expert_bank_lr_multiplier=expert_bank_lr_multiplier,
    )
    num_train_steps = first_step + plan.steps
    stores = load_sft_stores(stores_manifest)
    grug_trainer = GrugTrainerConfig(
        data_seed=data_seed,
        log_every=1,
        ema_beta=None,
        z_loss_weight=1e-4,
        offload_opt_state=True,
        master_param_mode=HERO_MASTER_PARAM_MODE,
        watch_mode=WatchMode.INLINE,
        training_data_mode=TrainingDataMode.MIXTURE,
        save_checkpoints=True,
        expert_axis_size=expert_axis_size,
        context_axis_size=context_axis_size,
        replica_axis_size=rung.task_count,
        max_grad_norm=HERO_MAX_GRAD_NORM,
        router_bias_mode=RouterBiasMode.FROZEN,
        special_tokens=special_token_init(first_step),
        sharding_dump_path=None,
    )
    train_resources = ResourceConfig.with_gpu(
        "H100", count=rung.gpus_per_task, cpu=32, ram="600g", disk="900g", replicas=rung.task_count
    )
    name = f"grug/{run_id}"
    version = resolve_version(name, version)
    length_statistics = harrier_length_statistics()
    logger.info(
        "Ladder SFT %s: %d updates of %d x %d tokens from step %d (%s optimizer state), Muon lr %.3g, "
        "Adam lr %.3g, banks on %s at %gx, warmup %d, decay over the last %d, stores %s",
        run_id,
        plan.steps,
        plan.batch_size,
        SFT_SEQ_LEN,
        plan.start_step,
        optimizer_state.value,
        sft_lr,
        optimizer.adam_lr,
        bank_optimizer.value,
        expert_bank_lr_multiplier,
        warmup,
        decay_steps,
        stores_manifest.name,
    )

    def build_config(ctx: StepContext) -> GrugRunConfig:
        permanent_checkpoint_path = prefix_join(ctx.output_path, "checkpoints")
        trainer = TrainerConfig(
            id=run_id,
            seed=0,
            train_batch_size=plan.batch_size,
            num_train_steps=num_train_steps,
            profiler=ProfilerConfig(enabled=False),
            mp=jmp.get_policy(HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE[HERO_MASTER_PARAM_MODE]),
            tracker=WandbConfig(
                save_code=False,
                entity="marin-community",
                project=wandb_project,
                tags=["grug", "moe", "sft", "scaling-ladder", "h100", f"shape-{size}", _stores_tag(stores_manifest)],
                group="h100-ladder-sft",
                name=run_id,
                replicate_path=ctx.output_path,
            ),
            watch=WatchConfig(interval=WATCH_INTERVAL),
            progress_watchdog=ProgressWatchdogConfig(
                step_timeout=STEP_TIMEOUT,
                process_timeout=PROCESS_STALL_TIMEOUT,
                startup_timeout=STARTUP_TIMEOUT,
            ),
            # Context shards hold no separate batch rows, so the batch count excludes them.
            mesh=grug_trainer_mesh_config(context_axis_size) if context_axis_size > 1 else MeshConfig(),
            use_explicit_mesh_axes=True,
            require_accelerator=True,
            allow_nondivisible_batch_size=False,
            # A fresh state resumes only its own saves, from the checkpointer's roots, and otherwise reads the
            # weights of `initialize_from`.
            load_checkpoint_path=None if fresh else [*checkpoint_resume_paths(ctx.output_path), initialize_from],
            load_checkpoint=None if fresh else True,
            initialize_from=initialize_from if fresh else None,
            checkpointer=CheckpointerConfig(
                base_path=permanent_checkpoint_path,
                temporary_base_path=temporary_checkpoint_base_path(ctx.output_path),
                save_interval=RESUME_SAVE_INTERVAL,
                keep=None,
                append_run_id_to_base_path=False,
                delete_old_temp_checkpoints=True,
                keep_last_temporary_checkpoints=1,
            ),
        )
        replay = harrier_long_context_data_config(
            ctx=ctx,
            start_step=0,
            max_seq_len=model.max_seq_len,
            validation=[],
            stats_path=ctx.artifact_path(length_statistics),
        )
        replay_stage = replay.train_weights[0][1] if isinstance(replay.train_weights, list) else replay.train_weights
        assert replay_stage is not None
        number_corruption = None
        leak = contamination is not None and contamination.leak_url is not None
        if contamination is not None and contamination.number_corruption is not None:
            number_corruption = NumberCorruptionConfig(
                probability=contamination.number_corruption, components=(SFT_POOLED_COMPONENT,)
            )
        components: dict[str, DatasetComponentBase] = {
            SFT_POOLED_COMPONENT: ConcatDatasetComponent(
                children={n: _store_component(s) for n, s in sorted(stores.items())}
            )
        }
        counts: dict[str, int] = {}
        block_sequences = plan.block_sequences
        if leak and block_sequences != plan.run_sequences:
            raise ValueError(f"a leak needs the run in one mixture block, got {plan.run_sequences} sequences")
        if leak:
            assert contamination.leak_url is not None and contamination.leak_tokens is not None
            counts[LEAK_COMPONENT] = max(1, round(contamination.leak_tokens / SFT_SEQ_LEN))
            components[LEAK_COMPONENT] = DatasetComponent(
                source=UrlDatasetSourceConfig(train_urls=[contamination.leak_url]),
                cache_dir=f"{contamination.leak_url.rsplit('/', 1)[0]}/cache/{run_id}",
                format=TextLmDatasetFormat(),
                pack=SFT_SEQ_LEN,
            )
            logger.info("Leak component: %d sequences (%d tokens)", counts[LEAK_COMPONENT], contamination.leak_tokens)
        # The leak displaces SFT and replay sequences in proportion.
        recipe_sequences = block_sequences - sum(counts.values())
        # Length-skew replay components are weighted per length bucket, so every bucket draws a whole count.
        # The bucket shares are read from the length-statistics artifact, which the fingerprint pass cannot
        # read; the fingerprint keeps component weights, which carry the same identity.
        replay_targets: dict[str, float] = {}
        replay_parents: dict[str, str] = {}
        for name_, weight in replay_stage.items():
            if weight <= 0:
                continue
            component = replay.components[name_]
            if ctx.is_fingerprint or not isinstance(component, LengthSkewDatasetComponent):
                replay_targets[name_] = weight
                replay_parents[name_] = name_
                continue
            for bucket, share in length_bucket_weights(component, SFT_SEQ_LEN).items():
                replay_targets[f"{name_}/{bucket}"] = weight * share
                replay_parents[f"{name_}/{bucket}"] = name_
        replay_counts = replay_sequence_counts(round(replay_fraction * recipe_sequences), replay_targets)
        for key, count in replay_counts.items():
            parent = replay_parents[key]
            components[REPLAY_COMPONENT_PREFIX + parent] = replay.components[parent]
            counts[REPLAY_COMPONENT_PREFIX + key] = count
        if final_turn_rows is not None:
            # These sequences come out of the SFT stores' share; replay keeps its count.
            components[FINAL_TURN_COMPONENT] = final_turn_rows.component()
            counts[FINAL_TURN_COMPONENT] = max(1, round(final_turn_rows.share * recipe_sequences))
            logger.info(
                "Final-turn rows %s: %d of %d sequences per mixture block",
                final_turn_rows.manifest.name,
                counts[FINAL_TURN_COMPONENT],
                block_sequences,
            )
        counts[SFT_POOLED_COMPONENT] = block_sequences - sum(counts.values())
        data = LmDataConfig(
            tokenizer=SFT_TOKENIZER,
            cache_dir=None,
            components=components,
            train_weights={name_: count / block_sequences for name_, count in counts.items()},
            # Only the leak component has a source; every other component has a prebuilt cache.
            auto_build_caches=leak,
            number_corruption=number_corruption,
            shuffle=True,
            block_cross_document_attention=True,
            # The run is a whole number of blocks, so each block draws exactly ``counts``.
            mixture_block_size=block_sequences,
            stop_strategy=StopStrategy.RESTART_STRATEGY,
            mixture_start_step=first_step,
        )
        return GrugRunConfig(
            model=model,
            data=data,
            resources=ctx.runtime_arg("train_resources"),
            tensorstore_cache_bytes=HERO_TENSORSTORE_CACHE_BYTES,
            optimizer=optimizer,
            trainer=dataclasses.replace(grug_trainer, trainer=trainer),
            eval=None,
            stop_after_steps=num_train_steps,
            processes_per_task=rung.gpus_per_task,
            max_retries_failure=MAX_RETRIES_FAILURE,
            max_task_failures=MAX_TASK_FAILURES,
        )

    return ArtifactStep(
        name=user_namespaced_name(name, version),
        version=version,
        artifact_type=HeroThroughputResult,
        run=run_grug,
        build_config=build_config,
        deps=(HARRIER_MIX_2026_08_18_STORE, length_statistics),
        runtime_args={"train_resources": train_resources},
    )


@click.command()
@click.option("--run-id", required=True, help="Run identifier for artifact and W&B names.")
@click.option("--size", required=True, type=click.Choice(H100_LADDER_SIZES), help="H100 ladder rung width.")
@click.option("--initialize-from-checkpoint", "initialize_from", required=True, help="The 65K phase's final step.")
@click.option("--nodes", type=click.IntRange(min=1), default=None, help="8-GPU nodes. Default: the rung's own count.")
@click.option(
    "--context-axis-size",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="GPUs per node each sequence is split over; the rest of the node is the expert axis.",
)
@click.option(
    "--number-corruption",
    type=click.FloatRange(0.0, 1.0),
    default=None,
    help="Replace each number in the SFT stores with this probability (contamination experiments).",
)
@click.option("--leak-url", default=None, help="JSONL of test documents to train on (contamination experiments).")
@click.option("--leak-tokens", type=click.IntRange(min=1), default=None, help="Tokens in --leak-url, with EOS.")
@click.option("--steps", type=click.IntRange(min=1), default=None, help="Override the SFT's update count.")
@click.option(
    "--sequences-per-update",
    type=click.IntRange(min=1),
    default=None,
    help="Override the sequences in one update (default: the LCE batch).",
)
@click.option("--data-seed", type=int, default=None, help="Seed for data order and draws.")
@click.option(
    "--lr-multiplier",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Scale the recipe Muon learning rate (1% of the rung's peak) for LR sweeps.",
)
@click.option(
    "--adam-muon-ratio",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Adam learning rate as a multiple of the Muon learning rate.",
)
@click.option(
    "--replay-fraction",
    type=click.FloatRange(min=0, max=1, max_open=True),
    default=SFT_REPLAY_FRACTION,
    show_default=True,
    help="Share of the mixture drawn from long-context replay.",
)
@click.option(
    "--optimizer-state",
    type=click.Choice([state.value for state in OptimizerState]),
    default=OptimizerState.RESTORE.value,
    show_default=True,
    help="Restore the checkpoint's optimizer state, or read only its weights and start the state fresh.",
)
@click.option(
    "--warmup",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Updates of linear warmup; needs --optimizer-state fresh.",
)
@click.option(
    "--decay-steps",
    type=click.IntRange(min=0),
    default=None,
    help="Updates of final linear decay to 0.1x; 0 for none. Default: the final tenth when restored, none when fresh.",
)
@click.option(
    "--bank-optimizer",
    type=click.Choice([bank.value for bank in BankOptimizer]),
    default=BankOptimizer.MUONH.value,
    show_default=True,
    help="Optimizer of the routed expert banks; adam trains them at the Adam rate and needs a fresh state.",
)
@click.option(
    "--bank-lr-multiplier",
    "expert_bank_lr_multiplier",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    help="Scale the Muon learning rate of the routed expert banks only.",
)
@click.option(
    "--stores-manifest",
    type=click.Choice(list(SFT_STORES_MANIFESTS)),
    default="2026.09.29",
    show_default=True,
    help="Release of the SFT stores.",
)
@click.option(
    "--final-turn-manifest",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help=f"Record of a pre-packed final-turn cache to add to the mixture, e.g. {MRCR_ACC_V4E_MANIFEST.name}.",
)
@click.option(
    "--final-turn-share",
    type=click.FloatRange(min=0, max=1, min_open=True, max_open=True),
    default=None,
    help=f"Share of sequences drawn from --final-turn-manifest, out of the SFT stores' share; Mochi's v4e run "
    f"had {MOCHI_V4E_SHARE:.5f}.",
)
@click.option("--wandb-project", default=SFT_WANDB_PROJECT, show_default=True, help="W&B project for the run.")
@build_options
def main(
    run_id: str,
    size: str,
    initialize_from: str,
    nodes: int | None,
    context_axis_size: int,
    number_corruption: float | None,
    leak_url: str | None,
    leak_tokens: int | None,
    steps: int | None,
    sequences_per_update: int | None,
    data_seed: int | None,
    lr_multiplier: float,
    adam_muon_ratio: float,
    replay_fraction: float,
    optimizer_state: str,
    warmup: int,
    decay_steps: int | None,
    bank_optimizer: str,
    expert_bank_lr_multiplier: float,
    stores_manifest: str,
    final_turn_manifest: Path | None,
    final_turn_share: float | None,
    wandb_project: str,
) -> ArtifactStep[HeroThroughputResult]:
    if (final_turn_manifest is None) != (final_turn_share is None):
        raise click.UsageError("--final-turn-manifest and --final-turn-share go together")
    final_turn_rows = None
    if final_turn_manifest is not None and final_turn_share is not None:
        final_turn_rows = FinalTurnRows(final_turn_manifest, final_turn_share)
    contamination = None
    if number_corruption is not None or leak_url is not None:
        contamination = SftContamination(number_corruption, leak_url, leak_tokens)
    return build_h100_ladder_sft_run(
        run_id=run_id,
        size=size,
        initialize_from=initialize_from,
        nodes=nodes,
        context_axis_size=context_axis_size,
        contamination=contamination,
        steps=steps,
        sequences_per_update=sequences_per_update,
        data_seed=data_seed,
        lr_multiplier=lr_multiplier,
        adam_muon_ratio=adam_muon_ratio,
        replay_fraction=replay_fraction,
        optimizer_state=OptimizerState(optimizer_state),
        warmup=warmup,
        decay_steps=decay_steps,
        bank_optimizer=BankOptimizer(bank_optimizer),
        expert_bank_lr_multiplier=expert_bank_lr_multiplier,
        stores_manifest=SFT_STORES_MANIFESTS[stores_manifest],
        final_turn_rows=final_turn_rows,
        wandb_project=wandb_project,
    )


if __name__ == "__main__":
    main()
