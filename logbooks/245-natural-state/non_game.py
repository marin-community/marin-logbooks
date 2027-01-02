# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Verify the Git trees and emit one separately auditable text per projected example."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import compare
import tiktoken


def sources(root):
    for source in sorted((root / "withdraw").glob("*.jsonl.gz")):
        yield "git", source, compare.conflicts(root, source.name.split(".")[0])
    yield "messages", root / "catalog-train.jsonl.gz", set()
    yield "cldr", root / "locales.jsonl.gz", set()


def export(root):
    seen = set()
    counts = Counter()
    orders = Counter()
    enc = tiktoken.get_encoding("cl100k_base")
    with gzip.open(root / "candidate.jsonl.gz", "wt") as out:
        for family, path, rejected in sources(root):
            with gzip.open(path) as stream:
                for line in stream:
                    row = json.loads(line)
                    if row["split"] != "candidate" or row.get("stop") in rejected:
                        continue
                    if family == "git":
                        branch = row["branches"][row["observed"]]
                        text = branch["prompt"] + "\n" + json.dumps(branch["answer"])
                        uid = row["stop"]
                        counts["git_existing"] += int(all("0" * 40 not in pair for pair in row["blobs"]))
                    else:
                        text = row["text"]
                        uid = row["id"]
                    prompt, answer = text.rsplit("\n", 1)
                    if prompt in seen:
                        counts["duplicate"] += 1
                        continue
                    seen.add(prompt)
                    label = json.loads(answer)
                    a, b = [branch["answer"] for branch in row["branches"]]
                    assert label in [a, b] and a[0] != b[0] and a[1] != b[1]
                    orders[family, label == a] += 1
                    counts[family] += 1
                    counts[family + "_tokens"] += len(enc.encode_ordinary(text))
                    counts[family + "_target"] += len(enc.encode_ordinary(answer))
                    out.write(json.dumps(dict(family=family, id=uid, text=text), ensure_ascii=False) + "\n")
    print(counts, orders)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
