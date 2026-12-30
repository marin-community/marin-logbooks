# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Distinguish truncation, format and prediction failures in ORD teacher training."""

import argparse
import json
import logging
import re
from collections import Counter
from itertools import batched

import fsspec
import yaml
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.pedagogical_rl.probe import tokenizer_for
from experiments.post_training.pedagogical_rl.reactions import REVISION, Reaction, splits
from experiments.post_training.pedagogical_rl.regression import WINDOW
from experiments.post_training.pedagogical_rl.snowball import MODEL

LOG = logging.getLogger(__name__)
REFERENCE = re.compile(
    r"\b(reference product|provided product|given product|the hint|was provided|gold product)\b", re.I
)


def classify(example: Reaction, row: dict, tokenizer) -> str:
    if row["finish"] == "length":
        return "truncated"
    text = tokenizer.decode(row["actions"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    lesson = example.lesson(text, row["finish"])
    if lesson is None:
        return "format"
    if not example.correct(lesson.target(), row["finish"]):
        return "incorrect"
    if len(tokenizer.encode(lesson.reasoning, add_special_tokens=False)) < WINDOW:
        return "short"
    if REFERENCE.search(lesson.reasoning):
        return "accepted_reference"
    return "accepted"


def audit(uri: str, train: dict[str, Reaction], tokenizer) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    config = yaml.safe_load(fs.cat_file(f"{path}/recipe.yaml"))
    assert config["method"] in {"teacher", "untrained"} and config["data_revision"] == REVISION
    steps = json.loads(fs.cat_file(f"{path}/complete.json"))["steps"]
    assert steps == config["steps"]
    coverage = set()
    for chunk in batched(range(1, steps + 1), 25):
        counts = Counter()
        distinct = set()
        for step in chunk:
            rows = json.loads(fs.cat_file(f"{path}/rollouts/{step}.json"))
            assert len(rows) == config["prompts"] * config["samples"]
            for row in rows:
                label = classify(train[row["id"]], row, tokenizer)
                counts[label] += 1
                if row["accuracy"] != float(label.startswith("accepted")):
                    raise ValueError("Regraded teacher accuracy disagrees with the stored rollout")
                if row["accuracy"]:
                    distinct.add(row["id"])
        coverage.update(distinct)
        LOG.info(
            "audit %d-%d distinct=%d cumulative=%d %s", chunk[0], chunk[-1], len(distinct), len(coverage), dict(counts)
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    audit(args.source, {example.id: example for example in splits()[0]}, tokenizer_for(MODEL))
