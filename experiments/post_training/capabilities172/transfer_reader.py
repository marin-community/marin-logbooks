# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Verify a local Snowball training shard through cached and padded examples."""

import asyncio
import json
import random
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import click
import jax.random as jrandom
import numpy as np
from haliax import Axis
from levanter.compat.hf_checkpoints import _embed_chat_template_in_tokenizer_config
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.formats import ChatLmDatasetFormat, preprocessor_for_format
from levanter.store.cache import CacheMetadata, TreeCache, _build_single_shard_cache
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import ArtifactStep

from experiments.sft.launcher import _levanter_train_config, build_chat_data_config

from . import breadth, compact_sft, transfer_collect

FRACTIONS = "9731890e2f8f32153bd272e5f9f5f64b8ac9074355ca0d12a4a76a7fb2d08413"
TOOLS = "8762af7fa736fc4f01f49726ea69f465bc8cc8c27d4df1eb6f899fff926f07af"
SEED = 1720110
VERSION = "2027.01.02.1"
CONTEXT = 512


PILOT_ROWS = 320


def pilot_sampler(config: LmDataConfig) -> LmDataConfig:
    """Permute one full pass before finite-source wrapping in this single-source pilot."""
    if set(config.components) != {"compact"}:
        raise ValueError("Expected one compact source")
    return replace(config, mixture_block_size=PILOT_ROWS)


async def verify_sampler(
    spec, config, cache_path: str, directory: Path, tok, expected: set[tuple[bytes, bytes]]
) -> dict:
    """Read the local cache through the launcher schedule and the actual train_set sampler."""
    component = replace(config.components["compact"], cache_dir=cache_path, flat_cache=True, source=None)
    local = replace(config, components={"compact": component}, auto_build_caches=False)
    train = _levanter_train_config(
        spec,
        model_config=spec.model.model,
        data_config=local,
        num_train_steps=spec.num_train_steps,
        initialize_from_hf=spec.model.model_ref,
        initialize_model_from_checkpoint_path=None,
        use_hf_model_config=True,
        eos_token_ids=spec.model.eos_token_ids,
        gpu_allocator=True,
    )
    export = directory / "export"
    hf = tok.as_hf_tokenizer()
    hf.save_pretrained(str(export))
    _embed_chat_template_in_tokenizer_config(hf, str(export), train.hf_save_chat_template)
    breadth.checked(export / "chat_template.jinja", transfer_collect.TOKENIZER["chat_template.jinja"])
    if json.loads((export / "tokenizer_config.json").read_text())["chat_template"] != spec.chat_template:
        raise ValueError("Embedded template changed")
    schedule = train.trainer.batch_schedule
    if train.data_seed is not None:
        raise ValueError("Unexpected data seed override")
    key = jrandom.split(jrandom.PRNGKey(train.trainer.seed), 4)[0]

    async def coverage(data):
        sampled = data.train_set(Axis("position", CONTEXT), schedule, key=key)
        observed = set()
        for step in range(train.trainer.num_train_steps):
            start = schedule.global_data_offset_by_step(step)
            batch = await sampled.get_batch(list(range(start, start + schedule.batch_size_at_step(step))))
            if len(batch) != compact_sft.BATCH:
                raise ValueError("Unexpected batch size")
            for example in batch:
                record = signature(example.tokens.array, example.loss_weight.array)
                if record not in expected:
                    raise ValueError(f"Unknown sample at step {step}")
                observed.add(record)
        return len(observed)

    baseline = await coverage(local)
    size = len(expected)
    if schedule.global_data_offset_by_step(train.trainer.num_train_steps) != size:
        raise ValueError("Training schedule does not cover one pass")
    pilot = pilot_sampler(local)
    verified = await coverage(pilot)
    if verified != size:
        raise ValueError(f"Incomplete epoch: {verified} distinct rows")
    return {
        "steps": train.trainer.num_train_steps,
        "default_block": local.mixture_block_size,
        "default_distinct": baseline,
        "pilot_block": pilot.mixture_block_size,
        "pilot_distinct": verified,
    }


def signature(tokens, weights) -> tuple[bytes, bytes]:
    return np.asarray(tokens, dtype=np.int32).tobytes(), np.asarray(weights, dtype=np.float32).tobytes()


async def verify(directory: Path, tokenizer: Path, rows: list[dict]) -> dict:
    """Exercise the local shard worker without a coordinator or training job."""
    data = ArtifactStep.adopt(
        "inputs/ih172/reader",
        VERSION,
        source="documents",
        read_only=True,
        config={"fractions": FRACTIONS, "tools": TOOLS, "seed": SEED},
    )
    spec = compact_sft.training_preset(
        "reader",
        "ih172/reader",
        data,
        version=VERSION,
        seq_len=CONTEXT,
        updates=len(rows) // compact_sft.BATCH,
        learning_rate=1e-6,
    ).recipe
    base = build_chat_data_config(spec, [str(directory)], str(tokenizer))
    pinned = replace(spec, chat_template=(tokenizer / "chat_template.jinja").read_text())
    config = build_chat_data_config(pinned, [str(directory)], str(tokenizer))
    component = config.components["compact"]
    tok = load_tokenizer(str(tokenizer))
    reference = ChatLmDatasetFormat(messages_field="messages", mask_user_turns=True).build_preprocessor(tok)(rows)
    original = base.components["compact"].format.build_preprocessor(tok)(rows)
    drift = sum(not np.array_equal(a["input_ids"], b["input_ids"]) for a, b in zip(reference, original, strict=True))
    source = component.source.get_shard_source("train")
    (shard,) = source.shard_names
    if list(source.open_shard_at_row(shard, 0)) != rows:
        raise ValueError("Training reader changed records")
    processor = preprocessor_for_format(component.format, tok, enforce_eos=config.enforce_eos)
    metadata = CacheMetadata(preprocessor_metadata=processor.metadata)
    result = _build_single_shard_cache(shard, 0, str(directory), source, processor, config.cache_options, metadata)
    cache = TreeCache.load(result["path"], processor.output_exemplar, metadata)
    dataset = config.build_token_datasets({"compact": cache}, Axis("position", CONTEXT), split="train")["compact"]
    if len(cache) != len(rows) or await dataset.async_len() != len(rows) or len(reference) != len(rows):
        raise ValueError("Training cardinality changed")
    expected_records = set()
    supervised = 0
    for start in range(0, len(rows), compact_sft.BATCH):
        indices = list(range(start, min(start + compact_sft.BATCH, len(rows))))
        cached = cache.get_batch_sync(indices)
        padded = await dataset.get_batch(indices)
        for index, record, example in zip(indices, cached, padded, strict=True):
            expected = reference[index]
            for field in ("input_ids", "assistant_masks"):
                if not np.array_equal(record[field], expected[field]):
                    raise ValueError(f"Cache changed {field} at {index}")
            ids, mask = expected["input_ids"], expected["assistant_masks"]
            weights = np.zeros(CONTEXT)
            weights[: len(ids) - 1] = mask[1:]
            if not np.array_equal(example.tokens[: len(ids)], ids) or not np.array_equal(example.loss_weight, weights):
                raise ValueError(f"Training tokens or weights changed at {index}")
            expected_records.add(signature(example.tokens, example.loss_weight))
            supervised += int(weights.sum())
    if len(rows) != PILOT_ROWS or len(expected_records) != len(rows):
        raise ValueError("Expected 320 distinct padded examples")
    coverage = await verify_sampler(pinned, config, result["path"], directory, tok, expected_records)
    return {
        **coverage,
        "default_drift": drift,
        "rows": len(rows),
        "supervised": supervised,
        "longest": max(len(r["input_ids"]) for r in reference),
    }


@click.command()
@click.argument("tokenizer", type=click.Path(path_type=Path, exists=True))
@click.argument("fractions", type=click.Path(path_type=Path, exists=True))
@click.argument("tools", type=click.Path(path_type=Path, exists=True))
def main(tokenizer: Path, fractions: Path, tools: Path):
    for name, digest in transfer_collect.TOKENIZER.items():
        breadth.checked(tokenizer / name, digest)
    lines = (
        breadth.checked(fractions, FRACTIONS).read_bytes().splitlines()
        + breadth.checked(tools, TOOLS).read_bytes().splitlines()
    )
    random.Random(SEED).shuffle(lines)
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / compact_sft.TRAIN_FILE).write_bytes(b"\n".join(lines) + b"\n")
        stats = asyncio.run(verify(directory, tokenizer.resolve(), list(map(json.loads, lines))))
    click.echo(json.dumps(stats))


if __name__ == "__main__":
    main()
