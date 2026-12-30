# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Prepare the official BrowseComp-Plus corpus and Qwen3-Embedding-8B index on a CPU host."""

import argparse
import hashlib
import io
import json
import logging
import pickletools
import random
import re
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

import fsspec
import numpy as np
import pyarrow.parquet as pq
import requests
from rigging.filesystem.s3_compat import configure_coreweave_s3

HUB = "https://huggingface.co/datasets/Tevatron/browsecomp-plus"
QUESTIONS = "144cff8e35b5eaef7e526346aa60774a9deb941f"
CORPUS = "b27b02bc3e45511b8b82a13e6f90ce761df726f6"
INDEX = "b3f37f70c33829eb09d04784a54277a31871fd63"
READER = "046949032b0328319cc9a02663a759ec601d9402"
READER_DIGEST = "d25c7565ee7c1d9c8ec37f610b1f67756db8f8924ac6b8175ffff6d261a0e32d"
COUNT = 100195
DIM = 4096
LOG = logging.getLogger(__name__)
EXCLUDE = re.compile(
    r"cryptanaly|cipher|private key|malware|exploit|pathogen|synthesi[sz]|virulen|weapon|biosafety|<\|", re.I
)


def fetch(url: str) -> bytes:
    response = requests.get(url, timeout=180)
    response.raise_for_status()
    return response.content


def document_vectors(data: bytes) -> tuple[np.ndarray, list[str]]:
    """Read just the published float buffer and numeric IDs without executing pickle operations."""
    ids = []
    arrays = []
    for op, value, _ in pickletools.genops(data):
        if op.name == "BINBYTES":
            arrays.append(np.frombuffer(value, dtype="<f4").reshape(-1, DIM))
        if op.name == "SHORT_BINUNICODE" and value.isdecimal():
            ids.append(value)
    (matrix,) = arrays
    if len(ids) != len(matrix) or not np.isfinite(matrix).all():
        raise ValueError("Malformed index shard")
    return matrix, ids


def queries(directory: Path, docs: set[str]) -> list[dict]:
    """Use the dataset authors' pinned public reader only for question fields and relevance labels."""
    script = fetch(
        f"https://raw.githubusercontent.com/texttron/BrowseComp-Plus/{READER}/scripts_build_index/decrypt_dataset.py"
    )
    if hashlib.sha256(script).hexdigest() != READER_DIGEST:
        raise ValueError("Changed benchmark reader")
    file = directory / "reader.py"
    file.write_bytes(script)
    reader = runpy.run_path(str(file))
    rows = []
    for i in range(6):
        body = fetch(f"{HUB}/resolve/{QUESTIONS}/data/test-{i:05d}-of-00006.parquet")
        table = pq.read_table(io.BytesIO(body), columns=["query_id", "query", "answer", "gold_docs"])
        for row in table.to_pylist():
            row["gold_docs"] = [d["docid"] for d in row["gold_docs"]]
            record = reader["transform_decrypt"](row, reader["DEFAULT_CANARY"], {"query_id"})
            if not record["gold_docs"] or not set(record["gold_docs"]) <= docs:
                raise ValueError("Missing gold documents")
            rows.append(record)
        LOG.info("Checked relevance labels for %d questions", len(rows))
    if len(rows) != 830 or len({r["query_id"] for r in rows}) != 830:
        raise ValueError("Unexpected query inventory")
    selected = [r for r in rows if not EXCLUDE.search(r["query"])]
    random.Random(224).shuffle(selected)
    if len(selected) < 780 or len({r["query"] for r in selected[:780]}) != 780:
        raise ValueError("Insufficient distinct queries")
    return selected[:780]


def prepare(output: str, directory: Path) -> None:
    configure_coreweave_s3()
    fs, path = fsspec.core.url_to_fs(output)
    if fs.exists(path):
        raise FileExistsError(output)
    docs = {}
    for i in range(7):
        data = fetch(f"{HUB}-corpus/resolve/{CORPUS}/data/train-{i:05d}-of-00007.parquet")
        for row in pq.read_table(io.BytesIO(data), columns=["docid", "text"]).to_pylist():
            docs[row["docid"]] = row["text"][:4096]
        LOG.info("Read %d documents", len(docs))
    if len(docs) != COUNT:
        raise ValueError("Incomplete document inventory")
    questions = queries(directory, set(docs))
    index_ids = []
    for i in range(1, 5):
        url = f"{HUB}-indexes/resolve/{INDEX}/qwen3-embedding-8b/corpus.shard{i}_of_4.pkl"
        matrix, ids = document_vectors(fetch(url))
        index_ids.extend(ids)
        with fs.open(f"{path}/matrix-{i}.npy", "wb") as fp:
            np.save(fp, matrix, allow_pickle=False)
        LOG.info("Indexed %d documents", len(index_ids))
    if len(index_ids) != COUNT or set(index_ids) != set(docs):
        raise ValueError("Corpus does not match the supplied index")
    fs.pipe_file(
        f"{path}/documents.json", json.dumps([[key, docs[key]] for key in index_ids], ensure_ascii=False).encode()
    )
    fs.pipe_file(f"{path}/questions.json", json.dumps(questions).encode())
    metadata = dict(
        questions=QUESTIONS,
        corpus=CORPUS,
        index=INDEX,
        documents=COUNT,
        train=630,
        test=150,
        gold=sum(len(r["gold_docs"]) for r in questions),
    )
    fs.pipe_file(f"{path}/complete.json", json.dumps(metadata).encode())
    LOG.info("Verified %s", metadata)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        prepare(args.output, Path(tmp))
