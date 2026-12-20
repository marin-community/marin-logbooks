# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Longmino (dolma3_longmino_pool) long buckets tokenized with the Marin tokenizer.

The llama3-tokenizer family in :mod:`experiments.datasets.longmino` keeps its original
artifact identities. This module is the long-context-extension (LCE) variant: the buckets
above 64k tokens, tokenized with the tokenizer the pretraining runs use, so their documents
can be mixed directly into a long-context stage.
"""

from marin.execution.lazy import ArtifactStep
from marin.experiment.data import dataset_main, hf_download, tokenized
from marin.processing.tokenize.tokenize import TokenizedCache

from experiments.datasets.longmino import _LONGMINO_BUCKET_DESCS
from experiments.marin_tokenizer import marin_tokenizer

LONGMINO_REVISION = "bb7828777019d4a2a0bfd81412a11395d09f705f"
LONGMINO_RAW_VERSION = "2026.06.28"
LONGMINO_MARIN_VERSION = "2026.12.19"
LONGMINO_LONG_BUCKETS = ("64k-128k", "128k-256k", "256k-512k", "512k-1M", "1M+")


def longmino_marin_datasets() -> dict[str, ArtifactStep[TokenizedCache]]:
    """Marin-tokenizer tokenized Longmino long buckets, keyed by length-bucket name."""
    raw = hf_download(
        "dolma3_longmino_pool",
        hf_id="allenai/dolma3_longmino_pool",
        revision=LONGMINO_REVISION,
        pin="dolma3_longmino_pool",
        version=LONGMINO_RAW_VERSION,
    )
    return {
        name: tokenized(
            f"dolma3_longmino_marin/{name}",
            tokenizer=marin_tokenizer,
            raw=raw,
            glob=f"data/*-{_LONGMINO_BUCKET_DESCS[name]}/*.jsonl.zst",
            version=LONGMINO_MARIN_VERSION,
        )
        for name in LONGMINO_LONG_BUCKETS
    }


if __name__ == "__main__":
    dataset_main(longmino_marin_datasets())
