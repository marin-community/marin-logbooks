# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0"]
# ///
"""Audit selected markup and measure saturation when merging already replayed shards."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken
from web_pack import CAP, rows, sources


def audit(root, pilot, previous):
    enc = tiktoken.get_encoding("cl100k_base")
    excluded = set()
    reserved = set()
    documents = set()
    repositories = set()
    counts = Counter()
    shards = set()
    for path in [pilot, *sorted(root.glob("part-*.jsonl.gz"))]:
        for doc in rows(path):
            if doc["split"] == "reserve" or path == pilot:
                excluded.update(sources(doc))
            if path == pilot:
                continue
            if doc["split"] == "reserve":
                reserved.add(doc["repo"])
            assert doc["id"] not in documents and doc["html_id"]
            documents.add(doc["id"])
            repositories.add(doc["repo"])
            counts[doc["kind"]] += 1
            counts["nodes"] += len(doc["nodes"])
            shards.add(doc["shard"])
    print("inputs", len(documents), len(repositories), len(shards), dict(counts))
    old = {row["id"] for row in rows(previous) if row["family"] == "markup"}
    selected = list(rows(root / "web-text.jsonl.gz"))
    unique = {row["id"]: row for row in selected}
    assert len(unique) == len(selected) == len({row["text"] for row in selected})
    print("previous", len(old), "shared contexts", len(old.intersection(unique)))
    pages = set()
    contents = set()
    owners = Counter()
    by_kind = defaultdict(Counter)
    stats = Counter()
    shard_ids = {shard: i for i, shard in enumerate(sorted(shards))}
    # Preserve the packer's order. Each pool independently applies its cap and signature filter.
    widths = [n for n in (1, 2, 4, 8, 16, 32, 64) if n <= len(shards) and len(shards) % n == 0]
    assert len(shards) in widths
    seen = defaultdict(set)
    caps = defaultdict(Counter)
    totals = defaultdict(Counter)
    for row in rows(root / "web-pairs.jsonl.gz"):
        if row["split"] != "candidate" or not row["all_links"]:
            continue
        if not (row["nondefault_conflict"] or row["priority"]):
            continue
        if excluded.intersection([row["html_id"], *(s[0] for s in row["sources"])]):
            continue
        case = row["case"]
        treatment = "removal" if row["nondefault_conflict"] else "priority"
        chosen = row if treatment == "removal" else row["priority"]
        signature = (tuple(case["props"]), tuple(case["initial"]), *(tuple(b["answer"]) for b in chosen["branches"]))
        length = len(enc.encode_ordinary(chosen["text"]))
        repo = row["repo"]
        for width in widths:
            pool = width, shard_ids[row["shard"]] % (len(shards) // width)
            if signature in seen[pool] or caps[pool][repo] >= CAP:
                continue
            seen[pool].add(signature)
            caps[pool][repo] += 1
            totals[width]["examples"] += 1
            totals[width]["tokens"] += length
            if width == len(shards):
                assert row["id"] in unique
        if row["id"] not in unique:
            continue
        saved = unique.pop(row["id"])
        assert saved["text"] == chosen["text"] and saved["treatment"] == treatment
        assert saved["family"] == "markup" and repo not in reserved and row["page"] in documents
        owners[repo] += 1
        pages.add(row["page"])
        contents.add(row["html_id"])
        kind = by_kind[row["kind"]]
        kind[treatment] += 1
        kind["tokens"] += length
        stats["unlabeled_page"] += row["labels"][0] == "no_license"
        stats["any_unlabeled"] += "no_license" in row["labels"]
        pick = int(row["id"][0], 16) % 2
        branch = chosen["branches"][pick]
        assert saved["text"].startswith(branch["prompt"] + " " + json.dumps(branch["answer"]))
        if treatment == "priority":
            normal, important = chosen["branches"]
            changed = [i for i in range(2) if normal["answer"][i] != important["answer"][i]]
            assert len(changed) == 1
            i = changed[0]
            assert normal["answer"][i] == case["initial"][i]
            assert normal["answer"][1 - i] != case["initial"][1 - i]
            stats["important" if pick else "normal"] += 1
        else:
            stats["selected_default"] += branch["answer"][pick] == case["empty"][pick]
            stats["selected_competing_nondefault"] += (
                case["edits"][pick]["competes"] and branch["answer"][pick] != case["empty"][pick]
            )
    assert not unique and max(owners.values()) <= CAP
    assert totals[len(shards)]["examples"] == len(selected)
    print("selected pages, file ids, repos", len(pages), len(contents), len(owners), dict(stats))
    for key, counter in sorted(by_kind.items()):
        print(key, dict(counter))
    for width in widths:
        print("shards per pool", width, "pools", len(shards) // width, "sum", dict(totals[width]))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
