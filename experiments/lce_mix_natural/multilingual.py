# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Length-select the 18 finepdfs language subsets into the four LCE bands: the multilingual share of A.

The per-language finepdfs sources in the hero manifest (``normalized/finepdfs/<lang>``) are normalized
text shards; only the language-merged aggregate was ever tokenized. Component A's 22.5B multilingual
share therefore has no cache to read, so this module builds one band cache per language and band and
writes it where :func:`experiments.lce_mix_natural.mix.multilingual_cache_dir` reads it, as extra A
cuts next to the prose bands. Nothing about the prose plan changes: those caches keep their own
moduli, and A's per-stage target re-splits across every A cut by measured supply.

Two passes, both in-region and both resumable:

- ``inventory``: read a bounded sample of each language's shards, encode the documents that could
  reach the 32k band (a character floor below any of these scripts' tokens-per-character), and report
  the measured tokens-per-character and the length distribution the plan needs.
- ``build``: for one language, read its shards through a shard-level modulus, keep the documents that
  could be long, encode them, and write each document into the band its exact token length falls in.
  A document is never truncated or split.

The shard-level modulus bounds the read and the encode to the share of the language the plan wants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from collections.abc import Sequence

import numpy as np
import pyarrow.parquet as pq
from fray.types import ResourceConfig
from levanter.store.cache import write_levanter_cache
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath, prefix_join
from transformers import AutoTokenizer, PreTrainedTokenizer
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset
from zephyr.input_file import InputFileSpec
from zephyr.readers import load_file

from experiments.datakit.hero_data import MANIFEST_PREFIX, manifest_path
from experiments.lce_mix_natural.inventory import consolidate_finished_shards
from experiments.lce_mix_natural.mix import (
    BAND_LOWER_BOUNDS,
    BAND_NAMES,
    MULTILINGUAL_SOURCES,
    multilingual_cache_dir,
)
from experiments.marin_tokenizer import marin_tokenizer

logger = logging.getLogger(__name__)

INVENTORY = "s3://marin-us-east-02a/marin/lcemix/multilingual/2026.12.23/inventory.json"
INVENTORY_DIR = "s3://marin-us-east-02a/marin/lcemix/multilingual/2026.12.23/inventory"
PLAN = "s3://marin-us-east-02a/marin/lcemix/multilingual/2026.12.23/plan.json"
WORKER = ResourceConfig(cpu=2, ram="24g", disk="32g")
# Byte-level BPE can emit at most one token per UTF-8 byte before adding special tokens.
MIN_LONG_BYTES = BAND_LOWER_BOUNDS[0] + 1
INVENTORY_DOCUMENTS = 1_500
INVENTORY_SHARDS = 2
# The multilingual share of A is 22.5B (§3); each language is sampled to about this much long supply,
# so the 18 together offer roughly twice the target and the supply-proportional re-split can meet it.
DEFAULT_PER_LANGUAGE_TOKENS = 2.5e9


_TOKENIZER: PreTrainedTokenizer | None = None


def tokenizer() -> PreTrainedTokenizer:
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(marin_tokenizer)
    return _TOKENIZER


def language_code(language: str) -> str:
    """The code of one finepdfs language subset, from its source name (``finepdfs/arb_Arab``) or the code."""
    return language.rsplit("/", 1)[-1]


def language_root(language: str) -> str:
    """The normalized text shards of one finepdfs language subset."""
    relative = json.loads(manifest_path().read_text())[f"normalized/finepdfs/{language_code(language)}"]
    return prefix_join(MANIFEST_PREFIX, relative)


def language_shards(language: str) -> list[str]:
    root = language_root(language)
    for pattern in ("outputs/main/*.parquet", "train/*.parquet", "*.parquet"):
        shards = sorted(str(entry) for entry in StoragePath(prefix_join(root, pattern)).glob())
        if shards:
            return shards
    raise FileNotFoundError(f"no text shards under {root}")


def band_of(length: int) -> int | None:
    """The band index of a document of *length* tokens, or ``None`` below the first band."""
    index = int(np.searchsorted(BAND_LOWER_BOUNDS, length, side="left")) - 1
    return index if index >= 0 else None


def kept(document_id: str, modulus: int) -> bool:
    """Whether this document is in the deterministic hash slice."""
    if modulus <= 1:
        return True
    digest = hashlib.sha256(str(document_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % modulus == 0


def _text(record: dict) -> str:
    return str(record.get("text") or "")


def inventory_language(language: str, *, documents: int, shards: int) -> dict:
    """Measured tokens-per-character and token-length distribution of one language, from a sample."""
    paths = language_shards(language)
    picked = [paths[int(index)] for index in np.linspace(0, len(paths) - 1, min(shards, len(paths))).astype(int)]
    encoder = tokenizer()
    documents_read = 0
    characters = 0
    encoded_characters = 0
    encoded_tokens = 0
    lengths: list[int] = []
    above = dict.fromkeys((str(lower) for lower in BAND_LOWER_BOUNDS), 0.0)
    for path in picked:
        with StoragePath(path).open("rb") as handle:
            rows = pq.ParquetFile(handle).metadata.num_rows
        sampled = 0
        local_lengths: list[int] = []
        for record in load_file(InputFileSpec(path=path, columns=["id", "text"])):
            text = _text(record)
            documents_read += 1
            sampled += 1
            characters += len(text)
            if len(text.encode("utf-8")) >= MIN_LONG_BYTES:
                tokens = len(encoder.encode(text, add_special_tokens=False))
                encoded_characters += len(text)
                encoded_tokens += tokens
                lengths.append(tokens)
                local_lengths.append(tokens)
            if sampled >= documents:
                break
        if sampled:
            for lower in BAND_LOWER_BOUNDS:
                above[str(lower)] += sum(length for length in local_lengths if length > lower) * rows / sampled
    scale = len(paths) / max(1, len(picked))
    return {
        "language": language,
        "shards": len(paths),
        "sampled_shards": len(picked),
        "documents": documents_read,
        "characters": characters,
        "encoded_documents": len(lengths),
        "encoded_characters": encoded_characters,
        "encoded_tokens": encoded_tokens,
        "tokens_per_character": encoded_tokens / encoded_characters if encoded_characters else 0.0,
        "long_tokens_above": above,
        "long_tokens": sum(length for length in lengths if length > BAND_LOWER_BOUNDS[0]),
        "shard_scale": scale,
        "estimated_long_tokens": above[str(BAND_LOWER_BOUNDS[0])] * scale,
        "estimated_tokens_above": {
            name: above[str(lower)] * scale for name, lower in zip(BAND_NAMES, BAND_LOWER_BOUNDS, strict=True)
        },
    }


def language_report_path(language: str, *, documents: int, shards: int) -> str:
    """Where one language's inventory is kept; the sample size is part of the name, so a changed sample re-measures."""
    return prefix_join(INVENTORY_DIR, f"{language_code(language)}-v2-d{documents}-s{shards}.json")


def inventory_task(task: tuple[str, int, int]) -> dict:
    """One language's inventory, as a task the job runner can ship by value.

    The result is written per language, so a preempted job resumes instead of re-reading every
    language's shards and re-encoding their long documents.
    """
    language, documents, shards = task
    path = language_report_path(language, documents=documents, shards=shards)
    if StoragePath(path).exists():
        return json.loads(StoragePath(path).read_text())
    row = inventory_language(language, documents=documents, shards=shards)
    StoragePath(path).parent.mkdirs()
    StoragePath(path).write_text(json.dumps(row, indent=1))
    return row


def inventory(languages: Sequence[str], *, documents: int, shards: int, max_workers: int) -> dict:
    """Per language, the long supply of every band scaled to the whole subset."""
    context = ZephyrContext(resources=WORKER, max_workers=min(max_workers, len(languages)), name="ml-inventory")
    tasks = [(language, documents, shards) for language in languages]
    measured = context.execute(Dataset.from_list(tasks).map(inventory_task)).results
    return {"languages": {row["language"]: row for row in measured}}


def band_moduli(report: dict, per_language_tokens: float) -> dict[str, int]:
    """One shard modulus per language: about *per_language_tokens* of long supply kept."""
    return {
        language: max(1, math.ceil(row["estimated_long_tokens"] / per_language_tokens))
        for language, row in report["languages"].items()
    }


def build_shard(task: tuple[str, int, int, int, str]) -> dict:
    """Encode one text shard once and write each of its long documents into its band's cache."""
    shard, position, total, modulus, language = task
    targets = {
        band: prefix_join(multilingual_cache_dir(language, band), f"part-{position:05d}-of-{total:05d}")
        for band in range(len(BAND_NAMES))
    }
    done = StoragePath(
        prefix_join(INVENTORY_DIR, f"build-{language_code(language)}-m{modulus}-{position}-of-{total}.json")
    )
    if done.exists():
        return json.loads(done.read_text())
    encoder = tokenizer()
    bands: dict[int, list[dict]] = {}
    for record in load_file(InputFileSpec(path=shard, columns=["id", "text"])):
        text = _text(record)
        if len(text.encode("utf-8")) < MIN_LONG_BYTES:
            continue
        tokens = encoder.encode(text, add_special_tokens=False)
        band = band_of(len(tokens))
        if band is None:
            continue
        bands.setdefault(band, []).append({"input_ids": np.asarray(tokens, dtype=np.int32)})
    written: dict[str, int] = {}
    for band, records in bands.items():
        target = targets[band]
        if StoragePath(prefix_join(target, ".success")).exists():
            written[BAND_NAMES[band]] = len(records)
            continue
        written[BAND_NAMES[band]] = write_levanter_cache(records, target, metadata={}, batch_size=16)["count"]
    result = {"shard": position, "bands": written}
    done.write_text(json.dumps(result))
    return result


def build_language(language: str, modulus: int, *, max_workers: int) -> dict:
    """Length-select one language subset into its four band caches, in one pass over its shards."""
    shards = language_shards(language)
    selected = [(shard, position) for position, shard in enumerate(shards) if position % max(1, modulus) == 0]
    tasks = [(shard, position, len(selected), modulus, language) for shard, position in selected]
    context = ZephyrContext(
        resources=WORKER, max_workers=min(max_workers, len(tasks)), name=f"ml-{language_code(language)}"
    )
    outcomes = context.execute(Dataset.from_list(tasks).map(build_shard)).results
    summary = {"language": language, "modulus": modulus, "shards": len(selected), "bands": {}}
    for band, name in enumerate(BAND_NAMES):
        cache = multilingual_cache_dir(language, band)
        shard_dirs = [prefix_join(cache, f"part-{position:05d}-of-{len(selected):05d}") for _, position in selected]
        shard_dirs = [path for path in shard_dirs if StoragePath(prefix_join(path, ".success")).exists()]
        # An empty band still gets its ledger, so the cut resolves and measures zero rather than
        # failing a later preflight.
        consolidate_finished_shards(shard_dirs, cache)
        summary["bands"][name] = {
            "documents": sum(int(row["bands"].get(name, 0)) for row in outcomes),
            "shards": len(shard_dirs),
            "cache": cache,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("inventory", "plan", "build"))
    parser.add_argument("--languages", default=",".join(MULTILINGUAL_SOURCES))
    parser.add_argument("--documents", type=int, default=INVENTORY_DOCUMENTS)
    parser.add_argument("--shards", type=int, default=INVENTORY_SHARDS)
    parser.add_argument("--per-language-tokens", type=float, default=DEFAULT_PER_LANGUAGE_TOKENS)
    parser.add_argument("--max-workers", type=int, default=48)
    args = parser.parse_args()
    configure_coreweave_s3()
    logging.basicConfig(level=logging.INFO)
    languages = [name for name in args.languages.split(",") if name]

    if args.mode == "inventory":
        report = inventory(languages, documents=args.documents, shards=args.shards, max_workers=args.max_workers)
        StoragePath(INVENTORY).parent.mkdirs()
        StoragePath(INVENTORY).write_text(json.dumps(report, indent=1))
        plan = band_moduli(report, args.per_language_tokens)
        StoragePath(PLAN).write_text(json.dumps(plan, indent=1))
        print(json.dumps(plan, indent=1))
        return

    plan = json.loads(StoragePath(PLAN).read_text())
    if args.mode == "plan":
        print(json.dumps(plan, indent=1))
        return

    for language in languages:
        source = f"finepdfs/{language_code(language)}"
        print(json.dumps(build_language(source, int(plan[source]), max_workers=args.max_workers), indent=1))


if __name__ == "__main__":
    main()
