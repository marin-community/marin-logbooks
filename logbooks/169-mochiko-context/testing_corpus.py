# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline tokenizer and synthetic retrieval cases for panel tests."""

import hashlib
import json
import string

from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from .corpus import Example
from .long_agents import write_panel
from .mrcr import CONDITIONS


def code_tokenizer(merges):
    alphabet = [*string.printable, "é", "ab"]
    backend = Tokenizer(models.BPE({c: i for i, c in enumerate(alphabet)}, merges))
    backend.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=backend)


def mrcr_scores(tmp_path, cases):
    panel = tmp_path / "panel.gz"
    rows, examples = [], []
    for index, (needles, distance, tokens, full, isolated, distracted) in enumerate(cases):
        uid = f"{needles}-0-{index}"
        example = Example("mrcr", uid, {k: k for k in CONDITIONS}, "a" * tokens, distance, needles)
        examples.append(example)
        bpt = {"4k": 4, "query": 6, "full": full, "oracle": 6 - isolated, "remove_needle": full + distracted}
        for name, bits in bpt.items():
            rows.append(
                dict(
                    source="mrcr",
                    uid=uid,
                    condition=name,
                    bits=bits * tokens,
                    n_bytes=tokens,
                    n_tokens=tokens,
                    target_hash=hashlib.sha256(example.target.encode()).hexdigest(),
                    prompt_hash=hashlib.sha256(name.encode()).hexdigest(),
                    distance=distance,
                    needles=needles,
                    greedy_exact=None,
                )
            )
    digest = write_panel(panel, examples)
    path = tmp_path / "scores.jsonl"
    path.write_text("".join(json.dumps(dict(row, dataset_hash=digest)) + "\n" for row in rows))
    return panel, path
