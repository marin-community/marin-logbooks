# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["chess==1.11.2","zstandard==0.25.0","tiktoken==0.14.0","tinycss2==1.4.0"]
# ///
"""Find exact partial restorations on the first-parent chain."""
import argparse
import gzip
import json
import re
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import scale
import sources
import tiktoken

PROJECTS = sources.REPOS | scale.REPOS
RESERVED = {"runtime", "flask"}
ABSENT = "0" * 40


def changes(path, tip):
    args = [
        "git",
        "-C",
        str(path),
        "log",
        "--first-parent",
        "--reverse",
        "--no-renames",
        "--raw",
        "--no-abbrev",
        "--no-ext-diff",
        "--no-textconv",
        "--format=@%H",
        tip,
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
        commit = None
        edits = {}
        for line in proc.stdout:
            if line.startswith(b"@"):
                if commit:
                    yield commit, edits
                commit = line[1:].strip().decode()
                edits = {}
            elif line.startswith(b":"):
                meta, name = line.rstrip(b"\n").split(b"\t", 1)
                if not re.fullmatch(rb"[a-zA-Z0-9_./+-]{1,140}", name):
                    continue
                mode, end, old, new, _ = meta.decode().split()
                if mode[1:] in ("100644", "100755", "000000") and end in ("100644", "100755", "000000") and old != new:
                    edits[name.decode()] = old, new
        if proc.wait():
            raise RuntimeError(path)
        if commit:
            yield commit, edits


def label(sha):
    return "absent" if sha == ABSENT else sha[:9]


def extract(root, out, project):
    repo, tip, notice = PROJECTS[project]
    path = root / f"{project}.git"
    (out / f"{project}-{notice}").write_bytes(
        subprocess.check_output(["git", "-C", str(path), "show", f"{tip}:{notice}"])
    )
    last = {}
    counts = Counter()
    tokens = tiktoken.get_encoding("cl100k_base")
    with gzip.open(out / f"{project}.jsonl.gz", "wt") as dest:
        for index, (commit, edits) in enumerate(changes(path, tip)):
            counts["commits"] += 1
            choice = None
            for key, (before, after) in edits.items():
                if key not in last:
                    continue
                prev = last[key]
                start, source, group = prev
                if group[key] != (after, before):
                    continue
                counts["restored"] += 1
                keep = next((k for k in group if k not in edits and last.get(k) is prev), None)
                if keep is None:
                    continue
                counts["partial"] += 1
                keys = sorted([key, keep])
                values = {v for k in keys for v in group[k]}
                if len(set(map(label, values))) != len(values):
                    continue
                original, updated = [[label(group[k][i]) for k in keys] for i in [0, 1]]
                final = [label(edits[k][1]) if k in edits else label(group[k][1]) for k in keys]
                assert final != original and final != updated
                prompt = (
                    "Track these two paths in order. Values are Git blob IDs or absent.\n"
                    + "\n".join(f"{k} {a} -> {b}" for k, a, b in zip(keys, original, updated, strict=True))
                    + f"\nAfter {index-start-1} intervening commits affecting neither path, restore "
                )
                branches = [
                    {
                        "prompt": (
                            prompt + f"{target} alone to its previous contents or absence.\nFinal values in order?"
                        ),
                        "answer": [a if k == target else b for k, a, b in zip(keys, original, updated, strict=True)],
                    }
                    for target in keys
                ]
                assert branches[keys.index(key)]["answer"] == final
                choice = dict(
                    repo=repo,
                    revision=tip,
                    start=source,
                    stop=commit,
                    distance=index - start,
                    blobs=[group[k] for k in keys],
                    observed=keys.index(key),
                    branches=branches,
                    split="diagnostic" if project in RESERVED else "candidate",
                )
                if ABSENT not in values:
                    break
            if choice:
                counts["pairs"] += 1
                counts["all_present"] += int(all(ABSENT not in pair for pair in choice["blobs"]))
                counts["gap10"] += int(choice["distance"] > 10)
                counts["tokens"] += sum(
                    len(tokens.encode_ordinary(a["prompt"] + "\n" + json.dumps(a["answer"]))) for a in choice["branches"]
                )
                dest.write(json.dumps(choice) + "\n")
            prev = (index, commit, edits)
            for key in edits:
                if len(edits) <= 100:
                    last[key] = prev
                else:
                    last.pop(key, None)
    print(project, dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("projects", nargs="+", choices=list(PROJECTS))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(extract, args.root, args.out, p) for p in args.projects]
        for job in jobs:
            job.result()
