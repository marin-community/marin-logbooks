# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0","tinycss2==1.5.1"]
# ///
"""Run both browser passes on independent, bounded blocks of permitted style inputs."""
import argparse
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import web_check
import web_priority


def block(root, deps, index):
    path = root / f"part-{index}.jsonl.gz"
    removal = root / f"remove-{index}.jsonl.gz"
    priority = root / f"priority-{index}.jsonl.gz"
    web_check.run([path], deps, removal)
    web_priority.run(argparse.Namespace(source=path, replay=removal, output=priority, deps=deps))
    print("finished", index, flush=True)


def plan(root):
    seen = set()
    count = 0
    for source in sorted(root.glob("web64-*.jsonl.gz")):
        with gzip.open(source) as stream:
            for row in map(json.loads, stream):
                if row["id"] not in seen:
                    seen.add(row["id"])
                    yield row
                count += 1
    print("Inputs", count, "distinct", len(seen), flush=True)


def blocks(root):
    rows = sorted(plan(root), key=lambda doc: (doc["split"] != "reserve", doc["kind"] == "sheet", doc["id"]))
    groups = 0
    for offset in range(0, len(rows), 140):
        with gzip.open(root / f"part-{groups}.jsonl.gz", "wt") as out:
            for row in rows[offset : offset + 140]:
                out.write(json.dumps(row) + "\n")
        groups += 1
    print("blocks", groups, flush=True)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("deps", type=Path)
    parser.add_argument("--blocks", nargs="+", type=int)
    args = parser.parse_args()
    jobs = args.blocks or range(blocks(args.root))
    with ProcessPoolExecutor(4) as pool:
        tasks = [pool.submit(block, args.root, args.deps, i) for i in jobs]
        for task in tasks:
            task.result()
