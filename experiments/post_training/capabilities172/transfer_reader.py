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
import numpy as np
from haliax import Axis
from levanter.data.text.formats import ChatLmDatasetFormat, preprocessor_for_format
from levanter.store.cache import CacheMetadata, TreeCache, _build_single_shard_cache
from levanter.tokenizers import load_tokenizer
from marin.execution.lazy import ArtifactStep

from experiments.sft.launcher import build_chat_data_config

from . import breadth, compact_sft, transfer_collect

FRACTIONS = "9731890e2f8f32153bd272e5f9f5f64b8ac9074355ca0d12a4a76a7fb2d08413"
TOOLS = "8762af7fa736fc4f01f49726ea69f465bc8cc8c27d4df1eb6f899fff926f07af"
SEED = 1720110
VERSION = "2027.01.02.1"
CONTEXT = 512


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
            supervised += int(weights.sum())
    return {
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
