# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced Mochi base log probabilities for frozen selector panels.

Run one Iris gang on 32 or 64 GB200s, four GPUs per task, with a coordinator
port. All ranks read the same panels and execute the same batches. Only rank
zero writes. Repeat --corpus and --out in matching order to reuse the restore.
Pass --smoke-first to check one document at all lengths before the full run,
or --smoke-only to score just that document and exit.
"""

import argparse
import json
import time
from dataclasses import dataclass
from importlib import import_module

import draccus
import jax
import numpy as np
from jax.experimental import multihost_utils
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from levanter.cutlass_kernel_cache import cutlass_kernel_cache, install
from levanter.distributed import DistributedConfig
from levanter.grug.sharding import compact_grug_mesh
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from transformers import AutoTokenizer

from experiments.grug.moe_hero_ep.hero_recipe import validate_model_split
from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer
from experiments.grug.moe_hero_ep.ops.vibe_check.config import sampling_model
from experiments.grug.moe_hero_ep.train import _move_tree_to_eval_mesh, expert_collapsed_eval_mesh
from experiments.marin_tokenizer import marin_tokenizer

native = import_module("logbooks.169-mochiko-context.native")
measure = import_module("logbooks.169-mochiko-context.measure")

CHECKPOINT = "s3://marin-us-east-02a/marin/grug/hero-lce-log65536sq-step390k/2026.08.19.2/checkpoints/step-393491"
CONDITIONS = ("4k", "64k", "full")
BATCH_TOKENS = 65_536


def progress(*args) -> None:
    if jax.process_index() == 0:
        print(*args, flush=True)


@dataclass(frozen=True)
class Scorer:
    model: Transformer
    mesh: jax.sharding.Mesh

    @property
    def lanes(self) -> int:
        return self.mesh.size // self.mesh.shape["context"]

    def score(self, tokens: np.ndarray, positions: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Read each host's local rows and replicate only the selected log probabilities."""
        start = time.monotonic()
        layout = NamedSharding(self.mesh, P(native.BATCH_AXES, None))

        def place(value: np.ndarray) -> jax.Array:
            return jax.make_array_from_callback(value.shape, layout, value.__getitem__)

        with jax.set_mesh(self.mesh):
            result = np.asarray(native.target_logprobs(self.model, place(tokens), place(positions), place(targets)))
        progress("scored", tokens.shape, "seconds", round(time.monotonic() - start, 2))
        return result


def restore(context: int) -> Scorer:
    """Restore FP32 masters and router bias on the training layout, then fold EP into data."""
    if jax.default_backend() != "gpu" or jax.device_count() not in (32, 64):
        raise ValueError("Use a gang of 32 or 64 GB200s")
    install(cutlass_kernel_cache())
    model = draccus.decode(GrugModelConfig, sampling_model())
    recipe = (
        model.hidden_dim,
        model.qk_mult,
        model.log_scaling_n_floor,
        model.log_scaling_alpha,
        model.log_scaling_power,
    )
    if recipe != (6144, 1.66, 65536, 0.1, 2.0):
        raise ValueError("Unexpected step-393491 model configuration")
    expert = jax.device_count() // context
    validate_model_split(model, context_axis_size=context, expert_axis_size=expert)
    train_mesh = compact_grug_mesh(expert_axis_size=expert, context_axis_size=context, replica_axis_size=1)
    progress("restoring", CHECKPOINT, train_mesh.shape, model.moe_implementation)
    with jax.set_mesh(train_mesh):
        weights = native._compute_weights(CHECKPOINT, model, train_mesh)
    mesh = expert_collapsed_eval_mesh(train_mesh)
    with jax.set_mesh(mesh):
        weights = jax.block_until_ready(_move_tree_to_eval_mesh(weights, train_mesh))
    progress("restored", mesh.shape)
    return Scorer(weights, mesh)


def score_panel(scorer: Scorer, groups: dict, digest: str) -> list[dict]:
    """Score the same teacher-forced targets as the Mochiko ladder with native Mochi attention."""
    results = measure.measure(scorer, groups, BATCH_TOKENS, num_devices=scorer.lanes, token_losses=True)
    config = scorer.model.config
    for row in results:
        row.update(
            dataset_hash=digest,
            checkpoint=CHECKPOINT,
            stage="ctx262k",
            size="d6144",
            qk=config.qk_mult,
            log_scaling_n_floor=config.log_scaling_n_floor,
            log_scaling_alpha=config.log_scaling_alpha,
            log_scaling_power=config.log_scaling_power,
            depth_ramp=0.0,
            uniform_ramp=0.0,
            query_adapter=None,
            adapter_sha256=None,
            tokenizer_revision=native.TOKENIZER_REVISION,
        )
    return results


def write_panel(out: str, rows: list[dict]) -> None:
    """Publish the completed panel on the coordinator only."""
    if jax.process_index() == 0:
        fs, key = filesystem_for(out)
        if fs.exists(key):
            raise FileExistsError(out)
        with fs.open(key, "wt") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        progress("wrote", len(rows), out)
    multihost_utils.sync_global_devices("panel-written")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", action="append", required=True)
    parser.add_argument("--out", action="append", required=True)
    parser.add_argument(
        "--conditions", nargs="+", choices=("4k", "16k", "32k", "64k", "128k", "full"), default=list(CONDITIONS)
    )
    parser.add_argument("--context-shards", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--token-losses", action="store_true", help="Per-token losses are always included.")
    smoke = parser.add_mutually_exclusive_group()
    smoke.add_argument("--smoke-only", action="store_true")
    smoke.add_argument("--smoke-first", action="store_true")
    args = parser.parse_args()
    if len(args.corpus) != len(args.out) or len(set(args.out)) != len(args.out):
        parser.error("Supply one distinct --out per --corpus")
    if args.smoke_only and len(args.corpus) != 1:
        parser.error("--smoke-only takes one panel")
    if not set(CONDITIONS) <= set(args.conditions) or len(set(args.conditions)) != len(args.conditions):
        parser.error("Require distinct conditions including 4k, 64k and full")

    DistributedConfig().initialize()
    configure_coreweave_s3()
    progress("hosts", jax.process_count(), "devices", jax.device_count(), "local", jax.local_device_count())
    for out in args.out:
        fs, key = filesystem_for(out)
        if fs.exists(key):
            raise FileExistsError(out)
    tokenizer = AutoTokenizer.from_pretrained(marin_tokenizer, revision=native.TOKENIZER_REVISION)
    scorer = restore(args.context_shards)
    for index, (path, out) in enumerate(zip(args.corpus, args.out, strict=True)):
        digest, examples = measure.read_examples(path, 0, None)
        if args.smoke_only:
            examples = examples[:1]
        ids = {(ex.source, ex.uid) for ex in examples}
        if len(ids) != len(examples) or any(set(args.conditions) - ex.prompts.keys() for ex in examples):
            raise ValueError("Duplicate documents or missing conditions in panel")
        if args.smoke_first and index == 0:
            smoke_rows = score_panel(scorer, measure.grouped_trials(tokenizer, examples[:1], args.conditions), digest)
            progress("smoke BPB", {r["condition"]: r["bits"] / r["n_bytes"] for r in smoke_rows})
        groups = measure.grouped_trials(tokenizer, examples, args.conditions)
        if max(width for width, _ in groups) > scorer.model.config.max_seq_len:
            raise ValueError("Input exceeds the pretrained context window")
        rows = score_panel(scorer, groups, digest)
        if len(rows) != len(ids) * len(args.conditions):
            raise ValueError("Incomplete panel")
        write_panel(out, rows)


if __name__ == "__main__":
    main()
