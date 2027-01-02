# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0","tinycss2==1.5.1"]
# ///
"""Require exact repeatability and cross-engine agreement for projected DOM traces."""
import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken
from styles import replay


def probe(pages, deps):
    batch = [{"mode": "joined"}]
    for doc in pages:
        batch.append(dict(sheets=[s["css"] for s in doc["sheets"]], nodes=doc["nodes"]))
    chromium, firefox = replay(batch, deps)
    print(chromium[:2], firefox[:2], flush=True)
    return zip(pages, chromium[2], firefox[2], strict=True)


def example(doc, case):
    tag = case["tag"]
    markup = "<" + tag
    if case["classes"]:
        markup += f' class="{case["classes"]}"'
    if case["id"]:
        markup += f' id="{case["id"]}"'
    markup += f"></{tag}>"
    props = ", ".join(case["props"])
    context = markup + "\n<style>\n" + case["css"] + "\n</style>\n"
    context += f"// {props} = " + json.dumps(case["initial"]) + "\n"
    branches = []
    for edit in case["edits"]:
        action = f'sheet.cssRules[{edit["rule"]}].style.removeProperty("{edit["prop"]}");'
        prompt = context + action + f"\n// {props} ="
        branches.append(dict(prompt=prompt, answer=edit["answer"]))
    assert branches[0]["answer"] != branches[1]["answer"]
    identity = hashlib.sha256(context.encode()).hexdigest()
    picked = branches[int(identity[0], 16) % 2]
    text = (
        picked["prompt"]
        + " "
        + json.dumps(picked["answer"])
        + "\n// Undo removal. "
        + props
        + " = "
        + json.dumps(case["initial"])
    )
    return dict(
        id=identity,
        text=text,
        branches=branches,
        case=case,
        page=doc["id"],
        repo=doc["repo"],
        commit=doc["commit"],
        licenses=doc["licenses"],
        html_id=doc["html_id"],
        sources=[(s["content_id"], s["licenses"]) for s in doc["sheets"]],
        split=doc["split"],
    )


def run(inputs, deps, out):
    by_kind = defaultdict(Counter)
    seen = set()
    authors = defaultdict(set)
    documents = defaultdict(set)
    tokens = tiktoken.get_encoding("cl100k_base")
    docs = []
    for path in inputs:
        with gzip.open(path) as stream:
            docs.extend(map(json.loads, stream))
    docs.sort(key=lambda d: d["split"] != "reserve")
    with gzip.open(out, "wt") as stream:
        for start in range(0, len(docs), 500):
            for doc, left, right in probe(docs[start : start + 500], deps):
                kind = doc.get("kind", "linked" if any(s["linked"] for s in doc["sheets"]) else "embedded")
                stats = by_kind[kind]
                stats["pages"] += 1
                stats["nodes"] += len(doc["nodes"])
                stats["chromium"] += len(left)
                stats["firefox"] += len(right)
                for case in left:
                    if case not in right:
                        continue
                    stats["agreed"] += 1
                    result = example(doc, case)
                    if result["id"] in seen:
                        continue
                    seen.add(result["id"])
                    authors[kind].add(doc["repo"])
                    documents[kind].add(doc["id"])
                    stats["unique"] += 1
                    stats[doc["split"]] += 1
                    for key in ["competes", "earlier", "important"]:
                        stats[key] += any(e[key] for e in case["edits"])
                    stats["same_rule"] += case["edits"][0]["rule"] == case["edits"][1]["rule"]
                    stats[doc["split"] + "_tokens"] += len(tokens.encode_ordinary(result["text"]))
                    stream.write(json.dumps(result) + "\n")
    for kind, c in by_kind.items():
        print(kind, len(authors[kind]), len(documents[kind]), dict(c), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("deps", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    run(args.inputs, args.deps, args.output)
