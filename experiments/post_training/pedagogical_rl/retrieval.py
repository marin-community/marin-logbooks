# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Exact dot-product search with the BrowseComp-Plus Qwen3-Embedding-8B index."""

import io
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import fsspec
import numpy as np
import torch
from cloud.iris.hf_model_cache import ensure_hugging_face_model_cache, stage_artifact_model
from rigging.filesystem.s3_compat import configure_coreweave_s3
from transformers import AutoModel, AutoTokenizer

from experiments.post_training.pedagogical_rl.search_data import CORPUS, COUNT, DIM, INDEX, QUESTIONS
from experiments.post_training.pedagogical_rl.snowball import MODEL

ENCODER = "Qwen/Qwen3-Embedding-8B"
REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
INSTRUCTION = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
LOG = logging.getLogger(__name__)


def cache():
    configure_coreweave_s3()
    return ensure_hugging_face_model_cache(ENCODER, REVISION, ttl_days=7, source_prefix=MODEL)


@dataclass(frozen=True)
class Question:
    query_id: str
    query: str
    answer: str
    gold_docs: list[str]


class SearchIndex:
    """Keep document embeddings and the query encoder on one dedicated GPU."""

    def __init__(self, root: str, directory: Path, device: int):
        fs, path = fsspec.core.url_to_fs(root)
        metadata = json.loads(fs.cat_file(f"{path}/complete.json"))
        if (metadata["questions"], metadata["corpus"], metadata["index"]) != (QUESTIONS, CORPUS, INDEX):
            raise ValueError("Incompatible retrieval data")
        rows = [Question(**row) for row in json.loads(fs.cat_file(f"{path}/questions.json"))]
        self.train, self.test = rows[:630], rows[630:]
        self.docs = dict(json.loads(fs.cat_file(f"{path}/documents.json")))
        self.ids = list(self.docs)
        if len(self.ids) != COUNT or len(self.test) != 150:
            raise ValueError("Incomplete search data")
        self.matrix = torch.cat(
            [
                torch.from_numpy(np.load(io.BytesIO(fs.cat_file(f"{path}/matrix-{i}.npy")), allow_pickle=False)).to(
                    device
                )
                for i in range(1, 5)
            ]
        )
        assert self.matrix.shape == (COUNT, DIM)
        uri, manifest = cache()
        local = directory / "encoder"
        stage_artifact_model(uri, manifest.identity, str(local))
        tokenizer = AutoTokenizer.from_pretrained(local, padding_side="left")
        if tokenizer is None:
            raise ValueError("The query encoder has no tokenizer")
        self.tokenizer = tokenizer
        self.model = AutoModel.from_pretrained(local, dtype=torch.bfloat16, device_map={"": device}).eval()
        LOG.info("Loaded %d documents and %d questions", len(self.ids), len(rows))

    @torch.no_grad()
    def retrieve(self, queries: list[str], k: int = 3) -> list[list[str]]:
        tokens = self.tokenizer(
            [INSTRUCTION + q for q in queries], padding=True, truncation=True, max_length=512, return_tensors="pt"
        )
        states = self.model(**tokens.to(self.matrix.device), use_cache=False).last_hidden_state
        query = torch.nn.functional.normalize(states[:, -1, :].float(), dim=-1)
        matches = (query @ self.matrix.T).topk(k).indices.tolist()
        return [[self.ids[i] for i in row] for row in matches]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    _, snapshot = cache()
    LOG.info("Ready %s at %s", ENCODER, snapshot.identity)
