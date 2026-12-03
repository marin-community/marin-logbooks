# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Inventory the pinned supplement and freeze a dataset-order-independent pilot sample."""

import ast
import csv
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

SUPPLEMENT = "fbf0ecf50f268d5344149e2f0097db6bede83737"
MAIN = "d7608f017a29ab256400ad4b73d5248d97204966"
ATLAS = "5c189924504d39376e0618936885d49dcaf84bab"
PACKAGE = "experiments/post_training/task_curation/datasets/swe_rebench_v2/"
REPO = "xgcm/xgcm"
SEED = "marin-12757-pilot-v1"
OUT = Path("artifacts/issue-12757")
HERE = Path(__file__).resolve().parent


def pinned_source(name):
    return subprocess.check_output(["git", "show", f"{ATLAS}:{PACKAGE}{name}"], text=True)


def batches(fs, dataset, pin, shards, columns):
    for i in range(shards):
        shard = f"data/train-{i:05}-of-{shards:05}.parquet"
        with fs.open(f"datasets/nebius/{dataset}@{pin}/{shard}", "rb", block_size=8192) as stream:
            reader = pq.ParquetFile(stream, pre_buffer=False)
            offset = 0
            for batch in reader.iter_batches(columns=columns, batch_size=256, use_threads=False):
                yield shard, offset, batch
                offset += batch.num_rows


def inventory():
    fs = HfFileSystem()
    # Use the group declarations without initializing any of the curation services.
    group_tree = ast.parse(pinned_source("groups.py"))
    groups = next(
        n.value
        for n in group_tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "GROUPS"
    )
    image_groups = {
        base: key.value
        for key, call in zip(groups.keys, groups.values, strict=True)
        for base in ast.literal_eval(call.args[1])
    }
    images = json.loads(pinned_source("inputs/base-image-bindings.json"))["images"]
    parsers = {
        node.name
        for node in ast.parse(pinned_source("upstream/log_parsers.py")).body
        if isinstance(node, ast.FunctionDef)
    }
    main_ids = set()
    for _, _, batch in batches(fs, "SWE-rebench-V2", MAIN, 1, ["instance_id"]):
        main_ids.update(value.casefold() for value in batch.column(0).to_pylist())

    seen = set()
    counts = Counter()
    by_recipe = Counter()
    pilot_candidates = []
    columns = [
        "instance_id",
        "repo",
        "base_commit",
        "install_config.base_image_name",
        "install_config.test_cmd",
        "install_config.log_parser",
        "FAIL_TO_PASS",
    ]
    for shard, offset, batch in batches(fs, "SWE-rebench-V2-PRs", SUPPLEMENT, 3, columns):
        for local, row in enumerate(batch.to_pylist(), offset):
            counts["input_rows"] += 1
            key = row["instance_id"].casefold()
            if key in seen:
                continue
            seen.add(key)
            config = row["install_config"]
            base, parser = config["base_image_name"], config["log_parser"]
            repo = row["repo"].casefold()
            group = image_groups.get(base)
            bound = group in images and "@sha256:" in images[group]
            named = any(t.strip() for t in row["FAIL_TO_PASS"] or [])
            supported = bool(bound and parser in parsers and named and config["test_cmd"].strip())
            counts["distinct_ids"] += 1
            counts["in_main_v2"] += key in main_ids
            counts["mapped_base"] += bound
            counts["known_parser"] += parser in parsers
            counts["has_named_f2p"] += named
            counts["static_candidates"] += supported
            by_recipe[(repo, base, parser, supported)] += 1
            if repo == REPO:
                pilot_candidates.append(
                    dict(
                        instance_id=row["instance_id"],
                        base_commit=row["base_commit"],
                        shard=shard,
                        row=local,
                        base=base,
                        parser=parser,
                        metadata_supported=supported,
                        in_main=key in main_ids,
                    )
                )
    # Sample distinct IDs regardless of individual recipe success; no outcome-based replacements.
    chosen = sorted(
        pilot_candidates, key=lambda r: hashlib.sha256((SEED + "/" + r["instance_id"].casefold()).encode()).digest()
    )[:10]
    assert len(chosen) == 10
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "inventory.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["repository", "base", "parser", "metadata_supported", "distinct_prs"])
        for key, count in sorted(by_recipe.items()):
            w.writerow([*key, count])
    counts["repository_count"] = len({k[0] for k in by_recipe})
    counts["pilot_population"] = len(pilot_candidates)
    summary = dict(source_revision=SUPPLEMENT, main_revision=MAIN, adapter_revision=ATLAS, counts=dict(counts))
    manifest = dict(
        dataset="nebius/SWE-rebench-V2-PRs",
        revision=SUPPLEMENT,
        repository=REPO,
        seed=SEED,
        order="ascending sha256(seed + '/' + casefold(instance_id)); first row per ID in shard order",
        sample=chosen,
    )
    for file, data in [(HERE / "pilot.json", manifest), (HERE / "inventory-summary.json", summary)]:
        body = json.dumps(data, indent=2) + "\n"
        if file.exists() and file.read_text() != body:
            raise ValueError(f"Result differs from frozen record: {file}")
        file.write_text(body)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    inventory()
