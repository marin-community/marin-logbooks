# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0"]
# ///
"""Keep paired metadata outside plain text and isolate the diagnostic by construction."""
import argparse
import gzip
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")
SOURCES = ["bulma", "flask", "bootstrap", "cargo", "django", "ts", "lichess"]


def compact(d, b):
    lines = d["raw"].splitlines()
    names = re.findall(r"^SAVEPOINT (\w+);", b["prompt"], re.M)
    target = re.search(r"ROLLBACK TO (\w+);", b["prompt"])[1]
    assert names.index(target) == b["survive"]
    entries = [x.split("\t") for x in lines]
    text = ["Initial credits by file", *(f"{p} +{n}" for n, _, p in entries)]
    text.append("Checkpoint before each debit, in file order")
    text.extend(f"{mark} -{line[1]}" for mark, line in zip(names[:-1], entries, strict=True))
    text.extend([f"Checkpoint {names[-1]}", f"Restore {target}. Balances in file order, then total"])
    values = {p: n for p, n, _ in b["answer"]}
    answer = [*(values[p] for _, _, p in entries), b["answer"][0][2]]
    return "\n".join(text), answer


def pack(raw, out):
    counts = defaultdict(Counter)
    structures = defaultdict(set)
    labels = defaultdict(set)
    groups = defaultdict(set)
    hashes = defaultdict(set)
    prompts = defaultdict(set)
    selected = defaultdict(list)
    with ExitStack() as stack:
        writers = {}

        def write(split, name, d):
            path = out / split / f"{name}.jsonl.gz"
            if path not in writers:
                path.parent.mkdir(exist_ok=True, parents=True)
                writers[path] = stack.enter_context(gzip.open(path, "wt", compresslevel=4))
            print(json.dumps(d, sort_keys=True), file=writers[path])

        for source in SOURCES:
            shutil.copyfile(raw / f"{source}.json", out / f"{source}.json")
            with gzip.open(raw / f"{source}.jsonl.gz", "rt") as stream:
                for line in stream:
                    d = json.loads(line)
                    split = d["split"]
                    family = "games" if source == "lichess" else "css" if source in ("bootstrap", "bulma") else "sql"
                    key = f"{split}-{family}"
                    groups[split].add(d["group"])
                    hashes[split].add(d["id"])
                    c = counts[key]
                    c["pairs"] += 1
                    if family == "sql":
                        # Ignore row permutation for near-duplicate reporting.
                        shape = tuple(sorted(d["raw"].splitlines()))
                    elif family == "css":
                        shape = tuple(d["raw"].splitlines()[1:])
                    else:
                        shape = d["group"]
                    structures[key].add(shape)
                    labels[key].add(tuple(sorted(json.dumps(b["answer"]) for b in d["branches"])))
                    wins = 0
                    for b in d["branches"]:
                        prompt = b["prompt"]
                        prompts[split].add(hashlib.sha256(prompt.encode()).digest())
                        if family == "sql":
                            t, y = compact(d, b)
                            b["compact"] = t
                            b["vector"] = y
                            c["compact_tokens"] += len(ENC.encode_ordinary(t + "\n" + json.dumps(y)))
                            c["compact_label"] += len(ENC.encode_ordinary(json.dumps(y)))
                            # Detect final checkpoint, otherwise undo one debit only.
                            names = re.findall(r"^SAVEPOINT (\w+);", prompt, re.M)
                            predicted = len(names) - 1 - int(f"ROLLBACK TO {names[-1]};" not in prompt)
                            wins += int(b["survive"] == predicted)
                        elif family == "css":
                            order = re.search(r"@layer top, ([^;]+);", prompt)[1].split(", ")
                            layer = prompt.split("Append stylesheet:\n@layer ")[1].split("{")[0]
                            # Always give the earlier layer priority, with access to normalized candidates.
                            wins += int((layer == order[0]) != b["restore"])
                        else:
                            checkpoint = re.search(r"Board after ply \d+: (\S+)", prompt)[1]
                            c["rank_copy"] += sum(
                                x == y for x, y in zip(checkpoint.split("/"), b["answer"].split("/"), strict=True)
                            )
                            wins += int(checkpoint == b["answer"])
                    c["strong_correct"] += wins
                    c["strong_joint"] += int(wins == 2)
                    write(split, source, d)
                    if split == "diagnostic":
                        selected[family].append(d)
        assert not groups["train"] & groups["diagnostic"]
        assert not hashes["train"] & hashes["diagnostic"]
        assert not prompts["train"] & prompts["diagnostic"]
        for family, docs in selected.items():
            # A single representative per diagnostic origin. Prefer deeper transactions.
            used = set()
            for d in sorted(docs, key=lambda x: (-x["features"]["depth"], x["id"])):
                group = d["group"] if family == "games" else d["doc"]
                if group in used:
                    continue
                used.add(group)
                write("suite", family, d)
                if len(used) == 64:
                    break
            print(family, len(used))
        shutil.copyfile(raw / "ignore.jsonl.gz", out / "suite/ignore.jsonl.gz")
        for src, split in [("bootstrap", "train"), ("bulma", "diagnostic")]:
            filename = f"{src}-full.jsonl.gz"
            shutil.copyfile(raw / filename, out / split / filename)
    for key, c in counts.items():
        c["unique_shapes"] = len(structures[key])
        c["unique_label_pairs"] = len(labels[key])
    print(dict(counts))
    (out / "audit.json").write_text(json.dumps(counts, indent=2, sort_keys=True))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    pack(args.raw, args.out)
