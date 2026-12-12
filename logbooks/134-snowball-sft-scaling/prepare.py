# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Stage pinned HF inputs and build hash-ranked nested trace subsets in Reno."""

import argparse
import hashlib
import json
import logging
import resource
from collections import Counter
from contextlib import ExitStack

import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from rigging.filesystem.transfer import copy

BASE = "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.10.05"
BASE_REVISION = "ac60d9401820953943f5a56e06f36e13c86b12d6"
DATA = "open-thoughts/OpenThoughts-Agent-SFT-100K"
DATA_REVISION = "45fb28fcc38d352133cb28a1c8a43a2f14fea97b"
TOKENIZER = "marin-community/marin-tokenizer-tools"
TOKENIZER_REVISION = "3f6879acdaf3dae7874b2d48c7d11b9d8c6faf09"
SIZES = (1000, 3162, 10000, 31623, 100000)
SEED = "snowball-sft-scaling-134-v1"
LOGGER = logging.getLogger(__name__)


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def trace_rows(root: str):
    for shard in range(10):
        path = f"{root}/data/train-{shard:05d}-of-00010.parquet"
        fs, key = filesystem_for(path)
        with fs.open(key, "rb") as stream:
            table = pq.ParquetFile(stream)
            for batch in table.iter_batches(batch_size=32, columns=["conversations", "trace_source"]):
                yield from batch.to_pylist()


def prepare(root: str) -> None:
    if not root.startswith("s3://marin-rno2a/"):
        raise ValueError("Run on cw-rno2a and write only the Reno bucket")
    configure_coreweave_s3()
    for source, destination in (
        (f"hf://{BASE}@{BASE_REVISION}", f"{root}/base"),
        (f"hf://{TOKENIZER}@{TOKENIZER_REVISION}", f"{root}/tokenizer"),
        (f"hf://datasets/{DATA}@{DATA_REVISION}", f"{root}/source"),
    ):
        LOGGER.info("Staging %s into %s", source, destination)
        copy(source, destination, recursive=True, no_clobber=True)
    ranked = []
    identities = set()
    sources = Counter()
    roles = Counter()
    for index, row in enumerate(trace_rows(f"{root}/source")):
        messages = row["conversations"]
        for message in messages:
            if set(message) != {"role", "content"}:
                raise ValueError(f"Unexpected message keys: {sorted(message)}")
            if not isinstance(message["content"], str):
                raise ValueError("Message content must be text")
            roles[message["role"]] += 1
        identity = hashlib.sha256(canonical(messages)).hexdigest()
        if identity in identities:
            raise ValueError("Duplicate conversation content; resolve trace-count semantics before training")
        identities.add(identity)
        rank = hashlib.sha256(f"{SEED}:{identity}".encode()).hexdigest()
        ranked.append((rank, index, identity))
        sources[row["trace_source"]] += 1
    if len(ranked) != SIZES[-1]:
        raise ValueError(f"Expected 100000 traces, got {len(ranked)}")
    ranked.sort()
    ranks = {row_index: rank for rank, (_, row_index, _) in enumerate(ranked)}
    manifests = {}
    with ExitStack() as stack:
        streams = {n: stack.enter_context((StoragePath(root) / f"subsets/{n}/train.jsonl").open("wb")) for n in SIZES}
        digests = {n: hashlib.sha256() for n in SIZES}
        counts = {n: Counter() for n in SIZES}
        for index, row in enumerate(trace_rows(f"{root}/source")):
            payload = canonical({"messages": row["conversations"]}) + b"\n"
            for n in SIZES:
                if ranks[index] < n:
                    streams[n].write(payload)
                    digests[n].update(payload)
                    counts[n][row["trace_source"]] += 1
        for n in SIZES:
            manifests[n] = {
                "traces": n,
                "sha256": digests[n].hexdigest(),
                "trace_sources": dict(counts[n]),
                "identity_sha256": hashlib.sha256(canonical([x[2] for x in ranked[:n]])).hexdigest(),
                "url": f"{root}/subsets/{n}/train.jsonl",
            }
    manifest = {
        "base": f"{BASE}@{BASE_REVISION}",
        "data": f"{DATA}@{DATA_REVISION}",
        "tokenizer": f"{TOKENIZER}@{TOKENIZER_REVISION}",
        "dataset_declared_license": "apache-2.0",
        "seed": SEED,
        "ranking": "sha256(seed + ':' + sha256(canonical conversations)); ascending; no replacement",
        "subsets": manifests,
        "message_roles": dict(roles),
        "trace_sources": dict(sources),
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    (StoragePath(root) / "manifest.json").write_text(json.dumps(manifest, indent=2))
    LOGGER.info("Preparation complete: %s", json.dumps(manifest))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    prepare(parser.parse_args().root)
