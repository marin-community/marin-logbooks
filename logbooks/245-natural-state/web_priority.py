# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0","tinycss2==1.5.1"]
# ///
"""Build matched priority flips with donor values from each input's own sheets."""
import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken
from styles import replay


def project(row, result):
    markup = row["text"].split("\n", 1)[0]
    props = ", ".join(row["case"]["props"])
    context = markup + "\n<style>\n" + result["css"] + "\n</style>\n"
    context += f"// {props} = " + json.dumps(row["case"]["initial"]) + "\n"
    context += f'element.style.cssText = "{result["preview"]}";\n'
    branches = []
    for branch in result["branches"]:
        prompt = context + f"// {props} = " + json.dumps(branch["during"]) + "\n"
        prompt += f'// append stylesheet\n<style>{branch["update"]}</style>\n'
        prompt += f'element.style.removeProperty("{result["p"]}");\n// {props} ='
        branches.append(dict(prompt=prompt, answer=branch["answer"]))
    assert branches[0]["answer"] != branches[1]["answer"]
    pick = branches[int(row["id"][0], 16) % 2]
    return dict(
        id=row["id"],
        split=row["split"],
        repo=row["repo"],
        page=row["page"],
        branches=branches,
        text=pick["prompt"] + " " + json.dumps(pick["answer"]),
    )


def run(args):
    with gzip.open(args.replay) as stream:
        by_page = defaultdict(list)
        for row in map(json.loads, stream):
            by_page[row["page"]].append(row)
    with gzip.open(args.source) as stream:
        pages = [doc for doc in map(json.loads, stream) if doc["id"] in by_page]
    enc = tiktoken.get_encoding("cl100k_base")
    counts = defaultdict(Counter)
    owners = defaultdict(Counter)
    with gzip.open(args.output, "wt") as out:
        for start in range(0, len(pages), 500):
            batch = pages[start : start + 500]
            inputs = [
                dict(sheets=[s["css"] for s in p["sheets"]], traces=[r["case"] for r in by_page[p["id"]]]) for p in batch
            ]
            a, b = replay([{"mode": "joined"}, *inputs], args.deps)
            for doc, left, right in zip(batch, a[2], b[2], strict=True):
                key = ("selector" if doc["kind"] == "sheet" else "markup", doc["split"])
                stats = counts[key]
                for row, one, two in zip(by_page[doc["id"]], left, right, strict=True):
                    stats["tested"] += 1
                    stats["chromium"] += bool(one)
                    stats["firefox"] += bool(two)
                    if not one or one != two:
                        continue
                    result = project(row, one)
                    stats["passed"] += 1
                    stats["tokens"] += len(enc.encode_ordinary(result["text"]))
                    stats["normal"] += int(int(row["id"][0], 16) % 2 == 0)
                    owners[key][row["repo"]] += 1
                    out.write(json.dumps(result) + "\n")
    for key, stats in counts.items():
        print(key, len(owners[key]), max(owners[key].values(), default=0), dict(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["deps", "source", "replay", "output"]:
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
