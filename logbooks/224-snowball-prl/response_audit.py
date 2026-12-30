# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Recheck reference patterns and thinking boundaries in stored student samples."""

import argparse
import json
import logging
import re
from collections import Counter
from itertools import batched

import fsspec
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.pedagogical_rl.probe import tokenizer_for
from experiments.post_training.pedagogical_rl.regression import END_THINK, LEAK, THINK
from experiments.post_training.pedagogical_rl.snowball import MODEL

LOG = logging.getLogger(__name__)
REFERENCE = re.compile(
    r"\b(?:(?:reference|provided|given|gold) (?:final )?(?:answer|product|solution|score)|the hint|was provided)\b",
    re.I,
)


def audit(uri: str, tokenizer) -> None:
    fs, path = fsspec.core.url_to_fs(uri)
    summary = json.loads(fs.cat_file(f"{path}/complete.json"))
    if summary.get("split") == "test":
        expected = {4: 760, 8: 4000}[summary["draws"]]
    elif summary["mode"] in ("student", "base", "direct"):
        expected = 500
    else:
        raise ValueError("Expected held-out student responses")
    paths = [p for p in fs.glob(f"{path}/*.json") if p.rsplit("/", 1)[1] not in ("complete.json", "scores.json")]
    assert len(paths) == expected
    counts = Counter()
    seen = set()
    phrases = Counter()
    unflagged_hits = set()
    for batch in batched(paths, 64):
        for raw in fs.cat(list(batch)).values():
            row = json.loads(raw)
            seen.add((row["id"], row["seed"]))
            text = tokenizer.decode(row["ids"], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if bool(LEAK.search(text)) != row["leak"]:
                raise ValueError("Original heuristic disagrees with stored labels")
            counts["original"] += row["leak"]
            matched = {m[0].lower() for m in REFERENCE.finditer(text)}
            counts["expanded"] += bool(matched)
            phrases.update(matched)
            if row.get("correct") and not matched:
                unflagged_hits.add(row["id"])
                counts["unflagged_correct"] += 1
            counts["forced"] += row["forced"]
            single = text.count(THINK) == text.count(END_THINK) == 1 and text.index(THINK) < text.index(END_THINK)
            counts["single_block"] += single
            counts["natural_block"] += single and not row["forced"]
    assert len(seen) == expected
    if summary.get("split") == "test":
        counts["unflagged_solved"] = len(unflagged_hits)
    LOG.info("responses %s %d %s phrases=%s", uri, expected, dict(counts), dict(phrases))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    tokenizer = tokenizer_for(MODEL)
    for source in args.input:
        audit(source, tokenizer)
