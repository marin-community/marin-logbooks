# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Snowball scaling campaign #134: tokenization and the archived Exp1 trainer."""

import argparse
import json
import logging
import math
from pathlib import Path

import draccus
import equinox as eqx
import jax
import numpy as np
import yaml
from fray.types import ResourceConfig
from levanter.data.text.datasets import DatasetComponent, LmDataConfig, UrlDatasetSourceConfig
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.distributed import DistributedConfig
from levanter.store.cache import TreeCache
from levanter.utils.thread_utils import blocking_wait
from marin.execution.lazy import OUT, ArtifactStep, apply, lower
from marin.execution.remote import remote
from marin.execution.step_runner import StepRunner
from marin.processing.tokenize.cache_stats import read_tokenized_cache_stats
from marin.processing.tokenize.tokenize import TokenizeConfig, TokenizedCache, tokenize
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from rigging.filesystem.transfer import copy
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.grug.checkpointing import load_grug_checkpoint
from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.post_training.long_loop.sft_runtime.export_writer import ExportConfig, export_weights, read_base_eos_ids
from experiments.post_training.long_loop.sft_runtime.import_hf import ImportConfig, convert
from experiments.post_training.long_loop.sft_runtime.model import GrugModelConfig, Transformer
from experiments.post_training.long_loop.sft_runtime.optimizer import GrugMoeMuonHConfig
from experiments.post_training.long_loop.sft_runtime.train import GrugRunConfig, run_grug

INPUTS = "s3://marin-rno2a/marin/experiments/sftscale134/inputs-v1"
OUTPUTS = "s3://marin-rno2a/marin/experiments/sftscale134/runs-v1"
SIZES = (1000, 3162, 10000, 31623, 94334)
RECIPE = Path(__file__).with_name("long_loop") / "specs/sft.yaml"
PACK = 256
LOGGER = logging.getLogger(__name__)


def input_artifact() -> ArtifactStep:
    return ArtifactStep.adopt("sftscale134-inputs", "2026.12.12.1", source=INPUTS)


def tokenized_subset(traces: int) -> ArtifactStep[TokenizedCache]:
    source = input_artifact()

    def config(ctx):
        root = ctx.artifact_path(source)
        if not ctx.is_fingerprint:
            manifest = json.loads((StoragePath(root) / "manifest.json").read_text())
            if str(traces) not in manifest["subsets"]:
                raise ValueError("Subset was not committed by preparation")
        return TokenizeConfig(
            train_paths=[prefix_join(root, f"subsets/{traces}/train.jsonl")],
            validation_paths=[],
            cache_path=ctx.output_path,
            tokenizer=f"{root}/tokenizer",
            format=ChatLmDatasetFormat(chat_template=MARIN_CHAT_TEMPLATE, mask_user_turns=True, pack=PACK),
            max_workers=1,
            worker_resources=ResourceConfig(cpu=2, ram="8GB", disk="8GB"),
            levanter_batch_size=32,
        )

    return ArtifactStep(
        name=f"sftscale134/tokenized/{traces}",
        version="2026.12.12.1",
        artifact_type=TokenizedCache,
        run=tokenize,
        build_config=config,
        deps=(source,),
    )


def import_base() -> None:
    """Import the staged 10/05 model and require exact tensor parity after restore."""
    DistributedConfig().initialize()
    configure_coreweave_s3()
    recipe = yaml.safe_load(RECIPE.read_text())
    convert(ImportConfig(f"{INPUTS}/base", None, draccus.decode(GrugModelConfig, recipe["model"]), f"{INPUTS}/native"))


def training_config(traces: int, cache: str, *, stop_after: int | None = None) -> GrugRunConfig:
    recipe = yaml.safe_load(RECIPE.read_text())
    steps = math.ceil(traces / 200)
    label = f"sftscale134-n{traces}" if stop_after is None else f"sftscale134-smoke-n{traces}"
    root = f"{OUTPUTS}/{label}"
    recipe["optimizer"]["type"] = GrugMoeMuonHConfig.get_choice_name(GrugMoeMuonHConfig)
    recipe["stop_after_steps"] = steps if stop_after is None else stop_after
    recipe["resources"].update(replicas=16, ram="192GB", target_cluster=None)
    # Smoke v4 measured a 95.1 GiB host peak; 192 GiB leaves headroom for unobserved nodes and longer runs.
    trainer = recipe["trainer"]["trainer"]
    trainer["progress_watchdog"].update(step_timeout=None, process_timeout=None, startup_timeout=None)
    trainer["id"] = label
    trainer["initialize_from"] = f"{INPUTS}/native/step-0"
    trainer["load_checkpoint"] = None
    trainer["load_checkpoint_path"] = None
    trainer["checkpointer"]["base_path"] = f"{root}/checkpoints"
    trainer["checkpointer"]["temporary_base_path"] = f"{root}/temporary-checkpoints"
    trainer["tracker"].update(id=label, name=label, project="snowball-sft-scaling")
    recipe["native_timing_root"] = f"{root}/timing"
    recipe["eval"] = None
    recipe["max_retries_failure"] = 0
    recipe["max_task_failures"] = 0
    recipe["data"] = draccus.encode(
        LmDataConfig(
            tokenizer=f"{INPUTS}/tokenizer",
            cache_dir=None,
            auto_build_caches=False,
            components={
                "ot-agent-top4": DatasetComponent(
                    source=UrlDatasetSourceConfig(train_urls=[], validation_urls=[], cache_dir=cache),
                    cache_dir=cache,
                    format=ChatLmDatasetFormat(chat_template=MARIN_CHAT_TEMPLATE, mask_user_turns=True, pack=PACK),
                    pack=PACK,
                    split="train",
                )
            },
            train_weights={"ot-agent-top4": 1.0},
            num_validation_sequences={},
            mixture_block_size=64000,
        )
    )
    return draccus.decode(GrugRunConfig, recipe)


def train(*, output: str, traces: int, cache: str, stop_after: int | None) -> None:
    configure_coreweave_s3()
    proof = json.loads((StoragePath(INPUTS) / "native/verification.json").read_text())
    if not proof["exact_parity"] or len(proof["tensors"]) != 502:
        raise ValueError("Incomplete 10/05 initializer parity proof")
    config = training_config(traces, cache, stop_after=stop_after)
    train_and_record(config, output=output, cache=cache, traces=traces)


def train_and_record(config: GrugRunConfig, *, output: str, cache: str, traces: int) -> None:
    """Record the dose, run SFT, and verify the selected permanent endpoint."""
    stats = read_tokenized_cache_stats(cache, "train")
    token_cache = TreeCache.load(
        prefix_join(cache, "train"),
        {"input_ids": np.zeros(0, dtype=np.int32), "assistant_masks": np.zeros(0, dtype=np.bool_)},
    )
    assistant_tokens = 0
    chunk_size = 1024 * 1024
    for offset in range(0, stats.total_tokens, chunk_size):
        masks = blocking_wait(
            token_cache.get_flat_field_batch("assistant_masks", [offset], min(chunk_size, stats.total_tokens - offset))
        )
        assistant_tokens += int(np.count_nonzero(masks[0]))
    assert config.stop_after_steps is not None
    positions = (
        config.trainer.trainer.batch_schedule.global_data_offset_by_step(config.stop_after_steps)
        * config.model.max_seq_len
    )
    record = {
        "config": draccus.encode(config),
        "raw_cache_tokens": stats.total_tokens,
        "cache_traces": stats.total_elements,
        "assistant_loss_tokens": assistant_tokens,
        "assistant_loss_fraction": assistant_tokens / stats.total_tokens,
        "scheduled_positions": positions,
        "scheduled_positions_per_trace": positions / traces,
        "nominal_token_passes": positions / stats.total_tokens,
    }
    (StoragePath(output) / "consumed.json").write_text(json.dumps(record, indent=2))
    LOGGER.info("Consumption receipt: %s", {key: value for key, value in record.items() if key != "config"})
    run_grug(config)
    selected = prefix_join(config.trainer.trainer.checkpointer.base_path, f"step-{config.stop_after_steps}")
    metadata = json.loads((StoragePath(selected) / "metadata.json").read_text())
    if metadata["step"] != config.stop_after_steps or metadata.get("is_temporary") is not False:
        raise ValueError("Final checkpoint is not permanent")
    (StoragePath(output) / "selected.json").write_text(json.dumps({"checkpoint": selected, "digest": digest(metadata)}))


def training_step(traces: int, *, stop_after: int | None = None) -> ArtifactStep:
    return apply(
        f"sftscale134/{'train' if stop_after is None else 'smoke'}/{traces}",
        remote(train, resources=ResourceConfig(cpu=2, ram="4GB", disk="8GB")),
        version="2026.12.12.1",
        output=OUT,
        traces=traces,
        cache=tokenized_subset(traces),
        stop_after=stop_after,
    )


def export_model(
    checkpoint: str,
    source_revision: str,
    destination: str,
    *,
    model: GrugModelConfig | None = None,
    tokenizer_root: str = f"{INPUTS}/tokenizer",
    base_model_root: str = f"{INPUTS}/base",
) -> None:
    DistributedConfig().initialize()
    configure_coreweave_s3()
    if model is None:
        model = draccus.decode(GrugModelConfig, yaml.safe_load(RECIPE.read_text())["model"])
    metadata = json.loads((StoragePath(checkpoint) / "metadata.json").read_text())

    def restore(path: str, metadata_digest: str, config: GrugModelConfig, mesh):
        if digest(json.loads((StoragePath(path) / "metadata.json").read_text())) != metadata_digest:
            raise ValueError("Checkpoint metadata changed")
        template = eqx.filter_eval_shape(Transformer.init, config, key=jax.random.key(0))
        state = load_grug_checkpoint(state={"params": template}, candidate=path, mesh=mesh, allow_partial=False)
        return jax.block_until_ready(state["params"])

    export_weights(
        ExportConfig(
            checkpoint,
            digest(metadata),
            model,
            destination,
            source_revision,
            model.max_seq_len,
            read_base_eos_ids(StoragePath(base_model_root)),
        ),
        restore,
        weights_kind="snowball_sft_frozen_router",
    )
    if jax.process_index() == 0:
        # Tokenizer identity is shared across base and every arm.
        fs, prefix = filesystem_for(tokenizer_root)
        for entry in fs.find(prefix):
            filename = entry.rsplit("/", 1)[-1]
            if filename.startswith("tokenizer") or filename in {"special_tokens_map.json", "chat_template.jinja"}:
                copy(f"s3://{entry}", prefix_join(destination, filename))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tokenize", "import", "train", "train-series", "smoke", "export", "config"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--traces", type=int, choices=SIZES, default=1000)
    parser.add_argument("--checkpoint")
    parser.add_argument("--source-revision")
    parser.add_argument("--destination")
    args = parser.parse_args()
    if args.stage == "import":
        import_base()
    elif args.stage == "export":
        export_model(args.checkpoint, args.source_revision, args.destination)
    elif args.stage == "train-series":
        for traces in SIZES:
            StepRunner().run([lower(training_step(traces))], dry_run=args.dry_run)
    elif args.stage == "config":
        config = training_config(args.traces, "s3://marin-rno2a/test-cache")
        print(json.dumps(draccus.encode(config), indent=2))
    else:
        step = (
            tokenized_subset(args.traces)
            if args.stage == "tokenize"
            else training_step(args.traces, stop_after=2 if args.stage == "smoke" else None)
        )
        StepRunner().run([lower(step)], dry_run=args.dry_run)
