# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build nested whole-trajectory DeepSeek Synthetic caches for the Phase 3 arms."""

import argparse
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat

import numpy as np
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from levanter.data.text.formats import ChatLmDatasetFormat
from levanter.store.cache import TreeCache
from levanter.utils.thread_utils import blocking_wait
from marin.processing.tokenize.tokenize import TokenizeConfig, tokenize
from phase3_inputs import REPO, REVISION, ROOT, SPLITS
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.chat_template import MARIN_CHAT_TEMPLATE

from experiments.post_training.sft_scaling import INPUTS, PACK

CONTEXT = 262_144
ARMS = ("pooled", "deepswe")
SEED = "snowball-sft-scaling-134-phase3-v1"
LOGGER = logging.getLogger(__name__)
ASSISTANT_WITH_WEIGHTS = """
    {%- set cut = message.get('budget_cut', false) -%}
    {%- set reasoning_cut = cut and message.get('reasoning_content')
          and not message.get('content') and not message.get('tool_calls') -%}
    {%- set response -%}
      {%- if message.get('reasoning_content') -%}
        {{- '<|start_think|>' ~ message.reasoning_content -}}
        {%- if not reasoning_cut -%}{{- '<|end_think|>' -}}{%- endif -%}
      {%- endif -%}
      {{- text(content) | trim -}}
      {{- tool_calls(message.get('tool_calls') or []) -}}
      {%- if not cut -%}{{- '<|eot_id|>' -}}{%- endif -%}
    {%- endset -%}
    {%- if message.get('weight', 1) == 1 -%}
      {% generation %}{{- response -}}{% endgeneration %}
    {%- else -%}
      {{- response -}}
    {%- endif -%}
    {%- if reasoning_cut -%}{{- '<|end_think|>' -}}{%- endif -%}
    {%- if cut -%}{{- '<|eot_id|>' -}}{%- endif -%}
"""


def chat_format() -> ChatLmDatasetFormat:
    before, generation, assistant = MARIN_CHAT_TEMPLATE.partition("{% generation %}")
    _, end_generation, after = assistant.partition("{% endgeneration %}")
    if not generation or not end_generation or "message.role == 'assistant'" not in before:
        raise ValueError("Missing assistant generation block in the fixed Snowball chat template")
    template = before + ASSISTANT_WITH_WEIGHTS + after
    return ChatLmDatasetFormat(chat_template=template, mask_user_turns=True, pack=PACK, slice_strategy="raise")


def trace_ids(shards: list[str]) -> set[str]:
    traces: set[str] = set()
    for shard in shards:
        with StoragePath(shard).open() as source:
            metadata = pq.read_table(source, columns=["trace_id", "n_train_tokens"])
            traces.update(row["trace_id"] for row in metadata.to_pylist() if row["n_train_tokens"] > 0)
    return traces


def nested_order(traces_by_split: dict[str, set[str]]) -> list[tuple[str, str]]:
    """Interleave deterministic per-split prefixes in proportion to their trace counts."""
    positions = []
    for split, traces in sorted(traces_by_split.items()):
        ranked = sorted(traces, key=lambda trace: hashlib.sha256(f"{SEED}:{split}:{trace}".encode()).digest())
        positions.extend(((index + 0.5) / len(ranked), split, trace) for index, trace in enumerate(ranked))
    return [(split, trace) for _, split, trace in sorted(positions)]


def write_shard(shard: str, selected: set[str], destination: StoragePath) -> tuple[set[str], int]:
    found: set[str] = set()
    rows = 0
    cols = ["id", "trace_id", "messages", "tools", "n_train_tokens"]
    with StoragePath(shard).open() as source, destination.open("wt") as output:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=24, columns=cols):
            for row in batch.to_pylist():
                if row["trace_id"] not in selected or row["n_train_tokens"] == 0:
                    continue
                if any(
                    message.get("weight") not in (0, 1) for message in row["messages"] if message["role"] == "assistant"
                ):
                    raise ValueError(f"Expected binary assistant weights in row {row['id']}")
                tools = json.loads(row["tools"]) if row["tools"] else []
                output.write(
                    json.dumps(
                        {"messages": row["messages"], "chat_template_kwargs": {"tools": tools}}, ensure_ascii=False
                    )
                    + "\n"
                )
                found.add(row["trace_id"])
                rows += 1
    return found, rows


def prepare(arm: str, size: str) -> None:
    root = StoragePath(ROOT)
    source = json.loads((root / "source-receipt.json").read_text())
    if (source["repository"], source["revision"], set(source["splits"])) != (REPO, REVISION, set(SPLITS)):
        raise ValueError("Phase 3 source receipt does not match the pinned non-AAII split list")
    splits = SPLITS if arm == "pooled" else ("deepswe",)
    shards = {split: source["splits"][split]["shards"] for split in splits}
    with ThreadPoolExecutor(max_workers=4) as pool:
        traces_by_split = dict(zip(splits, pool.map(trace_ids, shards.values()), strict=True))
        order = nested_order(traces_by_split)
        count = len(order) if size == "max" else int(size)
        if not 0 < count <= len(order):
            raise ValueError(f"Requested {count} traces for {arm}, but source contains {len(order)}")
        selected: dict[str, set[str]] = {split: set() for split in splits}
        for split, trace in order[:count]:
            selected[split].add(trace)
        target = root / f"subsets/{arm}/n{size}"
        rows = 0
        train_paths = []
        for split, split_shards in shards.items():
            outputs = [
                target / f"train/{StoragePath(path).name.removesuffix('.parquet')}.jsonl" for path in split_shards
            ]
            writes = pool.map(write_shard, split_shards, repeat(selected[split]), outputs)
            seen: set[str] = set()
            for output, (found, written) in zip(outputs, writes, strict=True):
                seen.update(found)
                if written:
                    train_paths.append(str(output))
                    rows += written
            if seen != selected[split]:
                raise ValueError(f"Incomplete trajectory selection for the {split} split")
    cache_root = str(target / "tokenized")
    tokenize(
        TokenizeConfig(
            train_paths=train_paths,
            validation_paths=[],
            tokenizer=f"{INPUTS}/tokenizer",
            cache_path=cache_root,
            format=chat_format(),
            max_workers=8,
            worker_resources=ResourceConfig(cpu=2, ram="8GB", disk="16GB"),
            levanter_batch_size=8,
        )
    )
    cache = TreeCache.load(
        f"{cache_root}/train", {"input_ids": np.zeros(0, dtype=np.int32), "assistant_masks": np.zeros(0, dtype=np.bool_)}
    )
    if len(cache) != rows:
        raise ValueError(f"Incomplete Phase 3 cache: expected {rows} rows, got {len(cache)}")
    offsets = blocking_wait(cache.flat_field_document_offsets("input_ids", 0, rows))
    lengths = np.diff(offsets)
    if not np.all((lengths > 0) & (lengths <= CONTEXT)):
        raise ValueError("Phase 3 cache contains a row outside the fixed Snowball context budget")
    receipt = {
        "source_revision": REVISION,
        "arm": arm,
        "seed": SEED,
        "selected_traces": count,
        "eligible_source_traces": len(order),
        "traces_by_split": {split: len(ids) for split, ids in selected.items()},
        "selection_sha256": hashlib.sha256(json.dumps(order[:count], separators=(",", ":")).encode()).hexdigest(),
        "rows": rows,
        "tokens": int(lengths.sum()),
        "max_row_tokens": int(lengths.max()),
        "cache": cache_root,
    }
    (target / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    LOGGER.info("Verified Phase 3 subset and token cache: %s", receipt)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("size", choices=("1000", "3162", "6177", "10000", "31623", "max"))
    args = parser.parse_args()
    configure_coreweave_s3()
    prepare(args.arm, args.size)
