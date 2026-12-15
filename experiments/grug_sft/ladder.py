# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reproduce Snowball's 64K -> 262K -> SFT stages on its May Recipe ladder."""

import argparse
import dataclasses
import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from fractions import Fraction

import equinox as eqx
import jax
import jmp
from fray.types import ResourceConfig
from haliax.partitioning import set_mesh
from levanter.checkpoint import CheckpointerConfig, load_checkpoint, save_checkpoint
from levanter.compat.hf_checkpoints import load_tokenizer
from levanter.data.text.datasets import (
    ConcatDatasetComponent,
    DatasetComponent,
    DatasetComponentBase,
    LmDataConfig,
    UrlDatasetSourceConfig,
)
from levanter.data.text.formats import TextLmDatasetFormat
from levanter.data.text.number_corruption import NumberCorruptionConfig
from levanter.grug.sharding import compact_grug_mesh
from levanter.tracker.wandb import WandbConfig
from levanter.trainer import TrainerConfig
from levanter.utils.jax_utils import leaf_key_paths
from levanter.utils.mesh import MeshConfig
from marin.execution.artifact import Artifact
from marin.execution.lazy import ArtifactStep, StepContext, run
from marin.training.training import LevanterCheckpoint, temporary_checkpoint_base_path
from rigging.filesystem.storage_path import StoragePath
from rigging.log_setup import configure_logging

from experiments.grug_sft import special_token_lr
from experiments.grug_sft import special_token_train as sft_train
from experiments.grug_sft.special_token_full_ab_grouped import MIX_PATH, STORE_MANIFEST
from experiments.grug_sft.special_token_lr import (
    ANCHORS,
    EXPECTED_ANCHOR_IDS,
    TOKENIZER,
    _sft_components,
    _store_info,
    replay_components,
)
from experiments.june_tpu_67b_a2b.dispatch import dispatch_grug_training_run
from experiments.june_tpu_67b_a2b.moe import train as lce_train
from experiments.june_tpu_67b_a2b.moe.heuristic_muonh import MoeMuonHHeuristic
from experiments.june_tpu_67b_a2b.moe.launch_2x_bs import GrugMoeMuonHResumeConfig
from experiments.june_tpu_67b_a2b.moe.launch_datakit_moe_mix import _datakit_components, _phase_weights
from experiments.june_tpu_67b_a2b.moe.model import GrugModelConfig
from experiments.june_tpu_67b_a2b.moe.optimizer import GrugMoeMuonHConfig

logger = logging.getLogger(__name__)
REFERENCE_BATCH_TOKENS = 8192 * 8192
# 15K updates at BS=4096, then 126K at BS=8192, all at sequence length 8192.
REFERENCE_PRETRAIN_TOKENS = (15_000 * 4096 + 126_000 * 8192) * 8192
DEFAULT_BATCH_TOKENS = 1_048_576
SFT_FRACTION = 253_911_629_824 / 318_767_104_000
REGION_PREFIX = "gs://marin-us-central2"
SOURCE_PREFIX = f"{REGION_PREFIX}/grug"
DEFAULT_VERSION = "2026.10.15.2"


class CheckpointLayout(StrEnum):
    LEGACY = "legacy-expert-weights"
    NATIVE = "native-expert-mlp"


class ParamDtype(StrEnum):
    """Dtype parameters and optimizer state are stored in; the forward pass computes in bfloat16 either way."""

    FLOAT32 = "float32"
    BFLOAT16 = "bfloat16"


class Stage(StrEnum):
    MIGRATE = "migrate"
    LCE_64K = "lce-64k"
    LCE_262K = "lce-262k"
    SFT = "sft"


@dataclass(frozen=True)
class Rung:
    width: int
    layers: int
    kv_heads: int
    pretrain_batch: int
    pretrain_steps: int
    checkpoint_directory: str
    pretrain_context: int
    namespace: str
    final_learning_rate: float
    checkpoint_layout: CheckpointLayout

    @property
    def pretrain_tokens(self) -> int:
        return self.pretrain_batch * self.pretrain_steps * self.pretrain_context

    @property
    def checkpoint(self) -> str:
        return f"{SOURCE_PREFIX}/{self.checkpoint_directory}/checkpoints/step-{self.pretrain_steps}"


RUNGS = {
    512: Rung(
        512,
        6,
        1,
        32,
        10980,
        "moe_may_compute_opt_d512_ep1-05c39b",
        4096,
        "grug/snowball-ladder",
        0.0,
        CheckpointLayout.LEGACY,
    ),
    768: Rung(
        768,
        8,
        1,
        64,
        16875,
        "moe_may_compute_opt_d768_ep1-579754",
        4096,
        "grug/snowball-ladder",
        0.0,
        CheckpointLayout.LEGACY,
    ),
    1024: Rung(
        1024,
        11,
        2,
        128,
        16080,
        "moe_may_compute_opt_d1024_ep1-4c1326",
        4096,
        "grug/snowball-ladder",
        0.0,
        CheckpointLayout.LEGACY,
    ),
    1280: Rung(
        1280,
        13,
        2,
        256,
        14325,
        "moe_may_compute_opt_d1280_ep1-b9a7ad",
        4096,
        "grug/snowball-ladder",
        0.0,
        CheckpointLayout.LEGACY,
    ),
}


OVERTRAINED_RUNGS = {
    512: Rung(
        512,
        6,
        1,
        128,
        90_122,
        "june_prep_moe_may_d512_ep2_no_long_rope_seq8192_sw2k-c9de46",
        8192,
        "users/held/snowball-overtrained",
        0.00531021298065282 * 0.05,
        CheckpointLayout.NATIVE,
    ),
    768: Rung(
        768,
        8,
        1,
        128,
        262_737,
        "june_prep_moe_may_d768_ep2_no_long_rope_seq8192_sw2k-2ffc9a",
        8192,
        "users/held/snowball-overtrained",
        0.003274504088117046 * 0.05,
        CheckpointLayout.NATIVE,
    ),
    1024: Rung(
        1024,
        11,
        2,
        512,
        161_648,
        "june_prep_moe_may_d1024_ep2_bs512_no_long_rope_seq8192_sw2k-17c621",
        8192,
        "users/held/snowball-overtrained",
        0.004394876054490523 * 0.05,
        CheckpointLayout.NATIVE,
    ),
}


@dataclass(frozen=True)
class StagePlan:
    stage: Stage
    context: int
    batch: int
    start_step: int
    steps: int
    target_tokens: Fraction
    learning_rate: float
    adam_lr: float

    @property
    def tokens(self) -> int:
        return self.steps * self.batch * self.context

    @property
    def end_step(self) -> int:
        return self.start_step + self.steps


def stage_plans(rung: Rung, batch_tokens: int = DEFAULT_BATCH_TOKENS) -> list[StagePlan]:
    """Scale the original stage budgets by the ratio of pre-LCE training tokens."""
    if batch_tokens < 262_144 or batch_tokens % 262_144:
        raise ValueError("Batch tokens must be a positive multiple of 262144")
    token_ratio = Fraction(rung.pretrain_tokens, REFERENCE_PRETRAIN_TOKENS)
    # May Recipe exponents, normalized to the production run rather than refitting SFT.
    lr_scale = float(token_ratio) ** -0.395 * (rung.width / 2560) ** -0.150
    lr_scale *= math.sqrt(batch_tokens / REFERENCE_BATCH_TOKENS)
    start = rung.pretrain_steps
    plans = []
    for stage, context, reference_steps, lr, adam_lr in (
        (Stage.LCE_64K, 65_536, 15_000, 0.000822, 0.000822 / (13 / 3)),
        (Stage.LCE_262K, 262_144, 1_000, 0.000264, 0.000264 / (13 / 3)),
        (Stage.SFT, 262_144, 4_750, 5e-5, 5e-5),
    ):
        target = token_ratio * reference_steps * REFERENCE_BATCH_TOKENS
        steps = max(1, round(target / batch_tokens))
        plan = StagePlan(
            stage, context, batch_tokens // context, start, steps, target, lr * lr_scale, adam_lr * lr_scale
        )
        plans.append(plan)
        start = plan.end_step
    return plans


def model_config(rung: Rung, plan: StagePlan, attention_implementation: str | None = None) -> GrugModelConfig:
    return GrugModelConfig(
        attention_implementation=attention_implementation,
        vocab_size=128_256,
        hidden_dim=rung.width,
        intermediate_dim=rung.width // 2,
        shared_expert_intermediate_dim=rung.width,
        num_layers=rung.layers,
        num_heads=rung.width // 128,
        num_kv_heads=rung.kv_heads,
        max_seq_len=plan.context,
        initializer_std=0.5 / math.sqrt(rung.width),
        qk_mult=1.57 if plan.stage in (Stage.MIGRATE, Stage.LCE_64K) else 1.75,
        disable_pko=True,
        disable_long_rope=True,
        use_array_stacked_blocks=False,
        sliding_window=2048,
    )


def heuristic_optimizer_config(rung: Rung, plan: StagePlan) -> GrugMoeMuonHConfig:
    """The rung's heuristic MuonH config at the plan's batch and context: the constants the LCE stages train with."""
    return MoeMuonHHeuristic().build_muonh_config(
        plan.batch, float(rung.pretrain_tokens), rung.width, seq_len=plan.context
    )


def optimizer_config(rung: Rung, plan: StagePlan) -> GrugMoeMuonHConfig:
    # On unstacked models RMSNorm scales are already 1D and route to Adam.
    base = dataclasses.replace(
        heuristic_optimizer_config(rung, plan),
        learning_rate=plan.learning_rate,
        adam_lr=plan.adam_lr,
        rmsnorm_to_adam=True,
    )
    if plan.stage == Stage.MIGRATE:
        return base
    if plan.stage == Stage.SFT:
        # Original SFT has a stable prefix, followed by linear decay in its final 10%.
        return dataclasses.replace(
            base,
            warmup=0,
            decay=max(1, plan.steps // 10),
            min_lr_ratio=0.1,
            weight_decay=0.0,
            beta1=0.9062,
            beta2=0.95,
            epsilon=3.8339433005718795e-15,
            max_grad_norm=None,
        )
    floor = 0.000264 / 0.000822 if plan.stage == Stage.LCE_64K else 0.2
    ramp_steps = max(1, math.ceil(plan.steps * 0.01)) if plan.stage == Stage.LCE_64K else 1
    return GrugMoeMuonHResumeConfig(
        **dataclasses.asdict(dataclasses.replace(base, min_lr_ratio=floor, max_grad_norm=None)),
        resume_step=plan.start_step,
        ramp_end_step=plan.start_step + ramp_steps,
        end_step=plan.end_step,
        lr_at_resume=rung.final_learning_rate if plan.stage == Stage.LCE_64K else plan.learning_rate,
        lr_at_ramp_end=plan.learning_rate,
    )


LEAK_COMPONENT = "contamination/leak"


@dataclass(frozen=True)
class SftContamination:
    """A controlled corruption of the SFT stage, for testing what evals detect.

    ``number_corruption`` replaces each number in the SFT stores (not the replay) with probability p.
    ``leak_url`` adds a text component of test documents, weighted so the stage reads each packed leak sequence once.
    """

    number_corruption: float | None = None
    leak_url: str | None = None
    leak_tokens: int | None = None

    def __post_init__(self):
        if (self.leak_url is None) != (self.leak_tokens is None):
            raise ValueError("leak_url and leak_tokens go together")
        if self.number_corruption is None and self.leak_url is None:
            raise ValueError("a contamination needs number_corruption or a leak")


def sft_data(
    plan: StagePlan,
    stores_manifest: str,
    contamination: SftContamination | None = None,
    run_id: str = "",
    replay_file: str = "replay_skew8.json",
) -> LmDataConfig:
    stores = {
        name: _store_info(name, record) for name, record in json.loads(StoragePath(stores_manifest).read_text()).items()
    }
    allocations = json.loads(MIX_PATH.read_text())["allocations_tokens"]
    block_size = plan.steps * plan.batch
    components, weights = _sft_components(stores, allocations, sft_fraction=SFT_FRACTION, block_size=block_size)
    sft_names = tuple(sorted(components))
    replay, replay_weights = replay_components(SFT_FRACTION, block_size, replay_file)
    components.update(replay)
    weights.update(replay_weights)
    number_corruption = None
    leak = contamination is not None and contamination.leak_url is not None
    if contamination is not None and contamination.number_corruption is not None:
        number_corruption = NumberCorruptionConfig(probability=contamination.number_corruption, components=sft_names)
    if leak:
        assert contamination is not None and contamination.leak_url is not None
        assert contamination.leak_tokens is not None
        # The mixture block spans the whole stage and floors each component's count, so this weight draws each
        # packed leak sequence exactly once (the epsilon keeps the floor from landing one short).
        leak_sequences = math.ceil(contamination.leak_tokens / plan.context)
        leak_weight = (leak_sequences + 1e-6) / (plan.steps * plan.batch)
        weights = {name: weight * (1 - leak_weight) for name, weight in weights.items()}
        weights[LEAK_COMPONENT] = leak_weight
        components[LEAK_COMPONENT] = DatasetComponent(
            source=UrlDatasetSourceConfig(train_urls=[contamination.leak_url]),
            cache_dir=f"{contamination.leak_url.rsplit('/', 1)[0]}/cache/{run_id}",
            format=TextLmDatasetFormat(),
            pack=plan.context,
        )
        logger.info(
            "Leak component weight %.6f (%d tokens, %d packed sequences)",
            leak_weight,
            contamination.leak_tokens,
            leak_sequences,
        )
    return LmDataConfig(
        tokenizer=special_token_lr.TOKENIZER,
        components=components,
        train_weights=weights,
        # Only the leak component has a source; every other component has a prebuilt cache.
        auto_build_caches=leak,
        shuffle=True,
        block_cross_document_attention=True,
        mixture_block_size=block_size,
        number_corruption=number_corruption,
    )


def resolve_component_cache(component: DatasetComponentBase, prefix: str) -> DatasetComponentBase:
    """Bind archived relative Datakit cache paths to their source region."""
    if isinstance(component, ConcatDatasetComponent):
        return dataclasses.replace(
            component,
            children={name: resolve_component_cache(child, prefix) for name, child in component.children.items()},
        )
    assert isinstance(component, DatasetComponent) and component.cache_dir is not None
    return dataclasses.replace(component, cache_dir=str(StoragePath(prefix) / component.cache_dir))


def lce_data(plan: StagePlan) -> LmDataConfig:
    if plan.stage == Stage.LCE_64K:
        components = {
            name: resolve_component_cache(component, REGION_PREFIX) for name, component in _datakit_components().items()
        }
        weights = _phase_weights(1)
    else:
        components, weights = replay_components(0.0, 49_152)
    return LmDataConfig(
        tokenizer=TOKENIZER,
        components=components,
        train_weights=weights,
        auto_build_caches=False,
        shuffle=True,
        block_cross_document_attention=True,
        mixture_block_size=49_152,
    )


def migrate_native_checkpoint(state, source: str, *, mesh):
    """Move May Recipe expert leaves into the expert_mlp node, including optimizer moments."""
    paths = jax.tree.leaves(leaf_key_paths(state))
    leaves, structure = jax.tree.flatten(state)
    source_paths = [path.replace(".expert_mlp.", ".") for path in paths]
    assert len(set(source_paths)) == len(source_paths)
    flat = dict(zip(source_paths, leaves, strict=True))
    loaded = load_checkpoint(flat, source, mesh=mesh, allow_partial=False)
    return jax.tree.unflatten(structure, [loaded[path] for path in source_paths])


def _migrate_local(config: lce_train.GrugRunConfig) -> None:
    trainer = config.trainer.trainer
    trainer.initialize()
    mesh = compact_grug_mesh(replica_axis_size=1, context_axis_size=config.trainer.context_axis_size)
    with set_mesh(mesh):
        state = eqx.filter_eval_shape(
            lambda: lce_train.initial_state(
                config.model,
                optimizer=config.optimizer.build(trainer.num_train_steps),
                mp=trainer.mp,
                key=jax.random.PRNGKey(trainer.seed),
                ema_beta=None,
            )
        )
        assert trainer.initialize_from is not None
        state = migrate_native_checkpoint(state, trainer.initialize_from, mesh=mesh)
        step = int(state.step)
        assert step == config.trainer.data_start_step
        save_checkpoint(
            state,
            step,
            f"{trainer.checkpointer.base_path}/step-{step}",
            is_temporary=False,
            metadata={"source_checkpoint": trainer.initialize_from},
        )


def run_migration(config: lce_train.GrugRunConfig) -> None:
    dispatch_grug_training_run(
        run_id=config.trainer.trainer.id,
        config=config,
        local_entrypoint=_migrate_local,
        resources=config.resources,
    )


def stage_step(
    rung: Rung,
    plan: StagePlan,
    source: ArtifactStep,
    *,
    source_step: int | None,
    version: str,
    resources: ResourceConfig,
    context_axis_size: int,
    model_axis_size: int,
    stores_manifest: str,
    contamination: SftContamination | None = None,
    arm: str | None = None,
    wandb_project: str = "snowball-ladder-lce-sft",
    replay_file: str = "replay_skew8.json",
    attention_implementation: str | None = None,
    expert_axis_size: int = 1,
    sft_data_config: Callable[[StagePlan, str], LmDataConfig] | None = None,
    seed: int = 0,
    optimizer: GrugMoeMuonHConfig | None = None,
    sft_weights_only_init: bool = False,
    param_dtype: ParamDtype = ParamDtype.FLOAT32,
    gradient_accumulation_steps: int = 1,
) -> ArtifactStep[LevanterCheckpoint]:
    stage_name = plan.stage if arm is None else f"{plan.stage}-{arm}"
    run_id = f"{rung.namespace.replace('/', '-')}-d{rung.width}-{stage_name}-{version}"

    def build_config(ctx: StepContext):
        source_path = ctx.artifact_path(source)
        if source_step is not None:
            source_path = f"{source_path}/checkpoints/step-{source_step}"
        mesh_axes = {"expert": expert_axis_size, "context": context_axis_size}
        if model_axis_size != 1:
            mesh_axes["model"] = model_axis_size
        trainer = TrainerConfig(
            id=run_id,
            seed=seed,
            train_batch_size=plan.batch,
            per_device_parallelism=1,
            num_train_steps=plan.end_step,
            initialize_from=source_path,
            mp=jmp.get_policy(f"params={param_dtype.value},compute=bfloat16,output=bfloat16"),
            use_explicit_mesh_axes=True,
            mesh=MeshConfig(
                axes=mesh_axes,
                compute_mapping={"batch": ["data", "expert"]},
            ),
            require_accelerator=True,
            allow_nondivisible_batch_size=False,
            tracker=WandbConfig(
                entity="marin-community",
                project=wandb_project,
                name=run_id,
                id=run_id,
                group=f"{rung.namespace.replace('/', '-')}-{version}",
                resume="allow",
            ),
            checkpointer=CheckpointerConfig(
                base_path=f"{ctx.output_path}/checkpoints",
                temporary_base_path=temporary_checkpoint_base_path(ctx.output_path),
                append_run_id_to_base_path=False,
                save_interval=timedelta(minutes=10),
                keep=None,
                keep_last_temporary_checkpoints=1,
            ),
        )
        common = dict(
            model=model_config(rung, plan, attention_implementation),
            optimizer=optimizer or optimizer_config(rung, plan),
            resources=ctx.runtime_arg("resources"),
            eval=None,
        )
        if plan.stage == Stage.SFT:
            return sft_train.GrugRunConfig(
                **common,
                data=(
                    sft_data(plan, stores_manifest, contamination, run_id, replay_file)
                    if sft_data_config is None
                    else sft_data_config(plan, run_id)
                ),
                trainer=sft_train.GrugTrainerConfig(
                    trainer=trainer,
                    data_start_step=plan.start_step,
                    max_data_epochs=1,
                    replica_axis_size=1,
                    expert_axis_size=expert_axis_size,
                    context_axis_size=context_axis_size,
                    model_axis_size=model_axis_size,
                    z_loss_weight=1e-4,
                    special_token_lr_ids=tuple(token for token, _ in ANCHORS),
                    special_token_lr_multiplier=math.sqrt(32),
                    reinitialize_token_ids=tuple(token for token, _ in ANCHORS),
                    reinitialize_token_anchors=EXPECTED_ANCHOR_IDS,
                    sft_weights_only_init=sft_weights_only_init,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                ),
            )
        return lce_train.GrugRunConfig(
            **common,
            data=lce_data(plan),
            trainer=lce_train.GrugTrainerConfig(
                trainer=trainer,
                data_start_step=plan.start_step,
                replica_axis_size=1,
                context_axis_size=context_axis_size,
                model_axis_size=model_axis_size,
                z_loss_weight=1e-4,
            ),
        )

    return ArtifactStep(
        name=f"{rung.namespace}/d{rung.width}/{stage_name}",
        version=version,
        artifact_type=LevanterCheckpoint,
        run={
            Stage.MIGRATE: run_migration,
            Stage.LCE_64K: lce_train.run_grug,
            Stage.LCE_262K: lce_train.run_grug,
            Stage.SFT: sft_train.run_grug,
        }[plan.stage],
        build_config=build_config,
        deps=(source,),
        runtime_args={"resources": resources},
    )


def ladder(
    rung: Rung,
    *,
    version: str,
    batch_tokens: int,
    resources: ResourceConfig,
    context_axis_size: int,
    model_axis_size: int,
    stores_manifest: str,
    stop_after: Stage,
) -> ArtifactStep[LevanterCheckpoint]:
    source = ArtifactStep.adopt(
        f"grug/sources/{rung.checkpoint_directory}/final", "2026.10.19", rung.checkpoint, kind=Artifact
    )
    plans = stage_plans(rung, batch_tokens)
    source_step = None
    if rung.checkpoint_layout == CheckpointLayout.LEGACY:
        source = stage_step(
            rung,
            dataclasses.replace(plans[0], stage=Stage.MIGRATE, steps=0, target_tokens=Fraction(0)),
            source,
            source_step=None,
            version=version,
            resources=resources,
            context_axis_size=1,
            model_axis_size=1,
            stores_manifest=stores_manifest,
        )
        source_step = rung.pretrain_steps
    for plan in plans:
        source = stage_step(
            rung,
            plan,
            source,
            source_step=source_step,
            version=version,
            resources=resources,
            context_axis_size=context_axis_size,
            model_axis_size=model_axis_size,
            stores_manifest=stores_manifest,
        )
        source_step = plan.end_step
        if plan.stage == stop_after:
            return source
    raise ValueError(f"Unknown final stage: {stop_after}")


def main() -> None:
    configure_logging(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ladder", choices=("compute-optimal", "overtrained"), default="compute-optimal")
    parser.add_argument("--width", type=int, choices=RUNGS, action="append")
    parser.add_argument("--version", default=DEFAULT_VERSION)
    parser.add_argument("--batch-tokens", type=int, default=DEFAULT_BATCH_TOKENS)
    parser.add_argument("--context-axis-size", type=int, default=4)
    parser.add_argument("--model-axis-size", type=int, default=1)
    parser.add_argument("--tpu-type", default="v4-32")
    parser.add_argument("--stores-manifest", default=STORE_MANIFEST)
    parser.add_argument(
        "--stop-after", type=Stage, choices=[Stage.LCE_64K, Stage.LCE_262K, Stage.SFT], default=Stage.SFT
    )
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--validate", action="store_true", help="Build and fingerprint the complete graph without submitting jobs"
    )
    args = parser.parse_args()
    rungs = OVERTRAINED_RUNGS if args.ladder == "overtrained" else RUNGS
    widths = args.width or list(rungs)
    if any(width not in rungs for width in widths):
        raise ValueError(f"Unavailable widths for {args.ladder}: {widths}")
    summary = []
    for width in widths:
        rung = rungs[width]
        for plan in stage_plans(rung, args.batch_tokens):
            summary.append(
                {
                    "width": width,
                    "stage": plan.stage,
                    "context": plan.context,
                    "batch": plan.batch,
                    "steps": plan.steps,
                    "start_step": plan.start_step,
                    "end_step": plan.end_step,
                    "target_tokens": float(plan.target_tokens),
                    "scheduled_tokens": plan.tokens,
                    "rounding_tokens": float(plan.tokens - plan.target_tokens),
                    "learning_rate": plan.learning_rate,
                    "adam_lr": plan.adam_lr,
                }
            )
            if plan.stage == args.stop_after:
                break
    print(json.dumps(summary, indent=2))
    if not (args.run or args.validate):
        return
    resources = ResourceConfig.with_tpu(args.tpu_type, zone="us-central2-b", preemptible=False)
    tokenizer = load_tokenizer(TOKENIZER)
    anchors = tuple(tuple(tokenizer.encode(text, add_special_tokens=False)) for _, text in ANCHORS)
    if anchors != EXPECTED_ANCHOR_IDS:
        raise ValueError(f"Tokenizer semantic anchors changed: {anchors}")
    handles = [
        ladder(
            rungs[width],
            version=args.version,
            batch_tokens=args.batch_tokens,
            resources=resources,
            context_axis_size=args.context_axis_size,
            model_axis_size=args.model_axis_size,
            stores_manifest=args.stores_manifest,
            stop_after=args.stop_after,
        )
        for width in widths
    ]
    if args.validate:
        for handle in handles:
            handle.lower()
            logger.info("Validated %s: %s", handle.name, handle.fingerprint())
        return
    for handle in handles:
        run(handle, max_concurrent=1)


if __name__ == "__main__":
    main()
