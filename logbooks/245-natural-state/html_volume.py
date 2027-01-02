# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Measure pre-filter HTML/CSS volume and loss at each gate. Output counts only."""
import argparse
import json
import os
import posixpath
import time
from collections import Counter

import pyarrow.parquet as pq
from inherit import LICENSES
from rigging.filesystem.buckets import filesystem_for
from web_pairs import MAX_SIZE, Page, eligible

PAGES = {".html", ".htm", ".xhtml"}


def audit(files, total):
    unique = {}
    ambiguous = set()
    for f in files:
        name = f["file_path"]
        if f["language"] in ("HTML", "CSS"):
            total[f["language"] + "_raw"] += 1
        if not name or not name.lower().endswith((".html", ".htm", ".xhtml", ".css")):
            continue
        if name in unique and unique[name]["content_id"] != f["content_id"]:
            ambiguous.add(name)
        unique[name] = f
    for name in ambiguous:
        del unique[name]
    paths = {"html": [], "css": []}
    for name, f in unique.items():
        suffix = posixpath.splitext(name)[1].lower()
        if suffix in PAGES:
            group = "html"
        elif suffix == ".css":
            group = "css"
        else:
            continue
        paths[group].append(name)
        length = len((f["content"] or "").encode())
        total[group] += 1
        total[group + "_bytes"] += length
        total[group + "_" + str(f["license_type"])] += 1
        if f["is_vendor"]:
            total[group + "_vendor"] += 1
        elif f["license_type"] != "permissive":
            total[group + "_license_reject"] += 1
        elif not f["detected_licenses"] or not set(f["detected_licenses"]) <= LICENSES:
            total[group + "_spdx_reject"] += 1
        elif not f["content"] or len(f["content"]) > MAX_SIZE:
            total[group + "_size_reject"] += 1
        else:
            total[group + "_eligible"] += 1
            total[group + "_kept_bytes"] += length
    total["both"] += int(bool(paths["html"] and paths["css"]))
    total["html_repos"] += int(bool(paths["html"]))
    styles = set(paths["css"])
    for name in paths["html"]:
        f = unique[name]
        text = f["content"]
        if not text or len(text) > MAX_SIZE:
            continue
        total["readable"] += 1
        if "<link" not in text.lower() and "<style" not in text.lower():
            continue
        parser = Page(name)
        try:
            parser.feed(text)
            parser.close()
        except (ValueError, AssertionError, RecursionError):
            total["parse_error"] += 1
            continue
        paths_found = [path for path, body in parser.styles if body is None and path in styles and not parser.base]
        embedded = any(body is not None for _, body in parser.styles)
        total["linked"] += int(bool(parser.links))
        total["embedded"] += int(embedded)
        total["resolved"] += int(bool(paths_found))
        total["matched_node"] += int(bool(parser.nodes and (paths_found or embedded)))
        if not eligible(f):
            continue
        total["embedded_html_eligible"] += int(embedded)
        total["resolved_html_eligible"] += int(bool(paths_found))
        allowed = [key for key in paths_found if eligible(unique[key])]
        total["resolved_both_eligible"] += int(bool(allowed))
        total["eligible_node"] += int(bool(parser.nodes and (allowed or embedded)))


def main(raw, count):
    replicas = int(os.environ["IRIS_NUM_TASKS"])
    rank = int(os.environ["IRIS_TASK_ID"].split("/")[-1].split(":")[0])
    fs, path = filesystem_for(raw)
    shards = sorted(p for p in fs.find(path) if p.endswith(".parquet"))
    assert len(shards) >= count
    start = time.monotonic()
    for index in range(rank, count, replicas):
        total = Counter()
        shard = shards[(2 * index + 1) * len(shards) // (2 * count)]
        with fs.open(shard, "rb") as source:
            for batch in pq.ParquetFile(source).iter_batches(batch_size=32, columns=["files"]):
                for row in batch.to_pylist():
                    total["repos"] += 1
                    audit(row["files"], total)
        print("volume", index, json.dumps(total), round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw")
    parser.add_argument("count", type=int)
    flags = parser.parse_args()
    main(flags.raw, flags.count)
