# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0"]
# ///
"""Separate projected natural withdrawals, priority interventions and an overlap-filtered mix."""
import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import tiktoken

CAP = 32


def rows(path):
    with gzip.open(path) as stream:
        yield from map(json.loads, stream)


def sources(doc):
    ids = {s["content_id"] for s in doc["sheets"]}
    if doc["html_id"]:
        ids.add(doc["html_id"])
    return ids


def records(root):
    parts = sorted(root.glob("part-*.jsonl.gz"))
    for part in parts:
        docs = {d["id"]: d for d in rows(part)}
        edits = {r["id"]: r for r in rows(part.with_name(part.name.replace("part-", "priority-")))}
        for row in rows(part.with_name(part.name.replace("part-", "remove-"))):
            doc = docs[row["page"]]
            yield doc, row, edits.pop(row["id"], None)
        assert not edits


def run(root, pilot):
    enc = tiktoken.get_encoding("cl100k_base")
    blocked = set()
    for path in [pilot, *sorted(root.glob("part-*.jsonl.gz"))]:
        for d in rows(path):
            if d["split"] == "reserve" or path == pilot:
                blocked.update(sources(d))
    seen = set()
    counts = defaultdict(Counter)
    repos = defaultdict(Counter)
    unique = defaultdict(set)
    selected = Counter()
    items = sorted(
        records(root),
        key=lambda entry: (
            entry[1]["split"] != "reserve",
            entry[0]["kind"] == "sheet",
            entry[2] is None,
            entry[1]["id"],
        ),
    )
    with gzip.open(root / "web-pairs.jsonl.gz", "wt") as raw, gzip.open(root / "web-text.jsonl.gz", "wt") as mix:
        for doc, row, priority in items:
            split = row["split"]
            group = "selector" if doc["kind"] == "sheet" else "markup"
            key = split, group
            c = counts[key]
            case = row["case"]
            if row["id"] in seen:
                c["duplicate"] += 1
                continue
            seen.add(row["id"])
            c["pairs"] += 1
            c[doc["kind"]] += 1
            repos[key, "pairs"][row["repo"]] += 1
            edits = case["edits"]
            compete = []
            shortcut = True
            earlier = False
            for i, e in enumerate(edits):
                assert e["answer"][1 - i] == case["initial"][1 - i] and e["answer"][i] != case["initial"][i]
                nondefault = e["answer"][i] != case["empty"][i]
                shortcut &= not nondefault
                compete.append(e["competes"] and nondefault)
                earlier |= compete[-1] and e["earlier"]
            c["default_solves_both"] += shortcut
            c["earlier"] += earlier
            c["nondefault_competes"] += any(compete)
            c["removal_tokens"] += len(enc.encode_ordinary(row["text"]))
            complete = sum(s["linked"] for s in doc["sheets"]) == doc["links"]
            c["all_links"] += complete
            if priority:
                assert priority["split"] == split and priority["repo"] == row["repo"]
                first, second = priority["branches"]
                assert (
                    first["prompt"] != second["prompt"]
                    and "}".join(second["prompt"].rsplit("!important}", 1)) == first["prompt"]
                )
                c["priority"] += 1
                c["priority_tokens"] += len(enc.encode_ordinary(priority["text"]))
                repos[key, "priority"][row["repo"]] += 1
            raw.write(
                json.dumps(
                    dict(
                        row,
                        kind=doc["kind"],
                        shard=doc["shard"],
                        page_path_hash=doc["page"],
                        labels=(
                            [doc["license_type"], *[s["license_type"] for s in doc["sheets"]]]
                            if "license_type" in doc
                            else []
                        ),
                        sheet_path_hashes=[s["path"] for s in doc["sheets"]],
                        all_links=complete,
                        nondefault_conflict=any(compete),
                        priority=priority,
                    )
                )
                + "\n"
            )
            if split != "candidate" or not (any(compete) or priority):
                continue
            if blocked & sources(doc):
                c["overlap"] += 1
                continue
            if not complete:
                c["incomplete"] += 1
                continue
            treatment = "removal" if any(compete) else "priority"
            chosen = row if treatment == "removal" else priority
            signature = (tuple(case["props"]), tuple(case["initial"]), *(tuple(r["answer"]) for r in chosen["branches"]))
            if signature in unique["mix"]:
                c["repeat"] += 1
                continue
            if selected[row["repo"]] >= CAP:
                c["capped"] += 1
                continue
            unique["mix"].add(signature)
            selected[row["repo"]] += 1
            c["mix"] += 1
            c["mix_" + treatment] += 1
            c["mix_tokens"] += len(enc.encode_ordinary(chosen["text"]))
            pick = chosen["branches"][int(row["id"][0], 16) % 2]
            c["mix_answer"] += len(enc.encode_ordinary(json.dumps(pick["answer"])))
            repos[key, "mix"][row["repo"]] += 1
            mix.write(json.dumps(dict(id=row["id"], family=group, treatment=treatment, text=chosen["text"])) + "\n")
    for key, c in sorted(counts.items()):
        print(key, dict(c))
        for kind in ["pairs", "priority", "mix"]:
            counter = repos[key, kind]
            print(kind, len(counter), max(counter.values(), default=0))
    print("selected", sum(selected.values()), len(selected))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
