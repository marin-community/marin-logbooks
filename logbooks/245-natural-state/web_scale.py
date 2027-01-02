# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0","tinycss2==1.5.1"]
# ///
"""Run both browser passes on independent, bounded blocks of style inputs."""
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


def plan(root, prefix):
    seen = set()
    count = 0
    for source in sorted(root.glob(f"{prefix}-*.jsonl.gz")):
        with gzip.open(source) as stream:
            for row in map(json.loads, stream):
                if row["id"] not in seen:
                    seen.add(row["id"])
                    yield row
                count += 1
    print("Inputs", count, "distinct", len(seen), flush=True)


def blocks(root, prefix):
    rows = sorted(plan(root, prefix), key=lambda doc: (doc["split"] != "reserve", doc["kind"] == "sheet", doc["id"]))
    groups = 0
    offset = 0
    while offset < len(rows):
        end = offset
        size = nodes = 0
        while end < len(rows) and end - offset < 500 and size < 12_000_000 and nodes < 5000:
            size += sum(len(sheet["css"]) for sheet in rows[end]["sheets"])
            nodes += len(rows[end]["nodes"])
            end += 1
        with gzip.open(root / f"part-{groups}.jsonl.gz", "wt", compresslevel=2) as out:
            for row in rows[offset:end]:
                out.write(json.dumps(row) + "\n")
        groups += 1
        offset = end
    print("blocks", groups, flush=True)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("deps", type=Path)
    parser.add_argument("--blocks", nargs="+", type=int)
    parser.add_argument("--prefix", choices=["web64", "html64"], required=True)
    args = parser.parse_args()
    jobs = args.blocks or range(blocks(args.root, args.prefix))
    with ProcessPoolExecutor(6) as pool:
        tasks = [pool.submit(block, args.root, args.deps, i) for i in jobs]
        for task in tasks:
            task.result()
