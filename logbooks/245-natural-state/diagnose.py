# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Measure one shortcut and one component-level control per held-out family."""
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path


def predictions(family, d, b):
    prompt = b["prompt"]
    if family == "css":
        order = re.search(r"@layer top, ([^;]+);", prompt)[1].split(", ")
        edit = prompt.split("Append stylesheet:\n@layer ")[1]
        # Oracle candidate values, but assume the first declared layer always wins.
        return (edit.split("{")[0] == order[0]) != b["restore"], not b["restore"]
    if family == "history":
        return b["distance"] == 1, b["distance"] == 0
    if family == "sql":
        names = re.findall(r"^SAVEPOINT (\w+);", prompt, re.M)
        k = len(names) - 1 - int(f"ROLLBACK TO {names[-1]};" not in prompt)
        return b["survive"] == k, b["distance"] == 0
    if family == "games":
        prior = re.search(r"Board after ply \d+: (\S+)", prompt)[1]
        return prior == b["answer"], not b["ignored"]
    # Predict a literal exception only and assume the sibling stays ignored.
    target, sibling = prompt.splitlines()[-2:]
    exceptions = {rule[1:].lstrip("/") for rule in prompt.splitlines() if rule.startswith("!")}
    guess = [sibling] if target in exceptions else [target, sibling]
    return guess == b["answer"], [target, sibling] == b["answer"]


for path in sorted(Path(sys.argv[1]).glob("*.jsonl.gz")):
    counts = Counter()
    with gzip.open(path, "rt") as stream:
        for line in stream:
            doc = json.loads(line)
            assert doc["split"] == "diagnostic"
            a, b = doc["branches"]
            assert a["answer"] != b["answer"] and a["prompt"] != b["prompt"]
            pair = [predictions(path.name.split(".")[0], doc, x) for x in (a, b)]
            counts["pairs"] += 1
            for name, results in zip(["shortcut", "apply"], zip(*pair, strict=True), strict=True):
                counts[name] += sum(results)
                counts[name + "_joint"] += all(results)
    print(path.name, counts)
