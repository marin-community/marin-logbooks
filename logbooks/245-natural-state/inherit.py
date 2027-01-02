# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Mine method overrides in Stack v3 without importing any project code."""
import argparse
import ast
import gzip
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import PurePosixPath

import pyarrow.parquet as pq
from rigging.filesystem.buckets import filesystem_for

LICENSES = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Unlicense", "CC0-1.0", "0BSD"}
IDENTIFIER = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{0,46}")


def scan(files, stats):
    """Index methods and explicit relative imports. Ambiguous paths are excluded."""
    classes = {}
    aliases = {}
    bases = {}
    paths = Counter(f["file_path"] for f in files)
    for file in files:
        path = file["file_path"]
        if not path.endswith(".py") or paths[path] != 1 or file["is_vendor"]:
            continue
        stats["python"] += 1
        if file["license_type"] != "permissive":
            continue
        stats["permissive"] += 1
        if not file["detected_licenses"] or not set(file["detected_licenses"]) <= LICENSES:
            continue
        stats["allowed"] += 1
        text = file["content"]
        if not text or len(text) > 150000 or "class " not in text or max(map(len, text.splitlines())) > 2048:
            continue
        try:
            tree = ast.parse(text)
        except (ValueError, SyntaxError, MemoryError, RecursionError, OverflowError):
            stats["parse_failed"] += 1
            continue
        for item in tree.body:
            if isinstance(item, ast.ImportFrom) and item.module and item.level == 1:
                src = str(PurePosixPath(path).parent / (item.module.replace(".", "/") + ".py"))
                for alias in item.names:
                    aliases[path, alias.asname or alias.name] = (src, alias.name)
            if not isinstance(item, ast.ClassDef) or not IDENTIFIER.fullmatch(item.name):
                continue
            key = path, item.name
            methods = sorted(
                {
                    f.name
                    for f in item.body
                    if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and IDENTIFIER.fullmatch(f.name)
                    and not f.decorator_list
                }
            )
            classes[key] = (methods, file)
            if len(item.bases) == 1 and isinstance(item.bases[0], ast.Name):
                bases[key] = item.bases[0].id
    for key, base in bases.items():
        parent = aliases.get((key[0], base), (key[0], base))
        if parent not in classes or parent[1] == key[1]:
            continue
        pm, pf = classes[parent]
        cm, cf = classes[key]
        shared = sorted(set(pm) & set(cm))
        if shared and len(cm) >= 2:
            stats["edges"] += 1
            stats["cross_file"] += int(parent[0] != key[0])
            stats["double_override"] += int(len(shared) > 1)
            second = (shared[1:] or [m for m in cm if m != shared[0]])[0]
            names = sorted([shared[0], second])
            yield parent[1], key[1], names, [n for n in names if n in pm], pf, cf


def intervention(parent, child, names, inherited):
    """Use CPython lookup over inert labels. Data only enter as ordinary attribute names."""
    owner = type(parent, (), dict.fromkeys(inherited, parent))
    sub = type(child, (owner,), dict.fromkeys(names, child))
    prompt = (
        f"{parent} defines {', '.join(inherited)}. {child} subclasses {parent} and defines {', '.join(names)}.\n"
        f"Replace {parent}.{inherited[0]} with a newer implementation in {parent}.\n"
    )
    setattr(owner, inherited[0], parent + "-new")
    branches = []
    for name in names:
        delattr(sub, name)
        answer = [getattr(sub, n, "missing") for n in names]
        branches.append(
            dict(
                prompt=prompt
                + f"Delete only {child}.{name}. For {child}, report the implementation of "
                + ", ".join(names)
                + f" in that order. Use {parent}-new for the replacement, the defining class "
                "for an original, or missing for no implementation.",
                answer=answer,
            )
        )
        setattr(sub, name, child)
    assert branches[0]["answer"] != branches[1]["answer"]
    return branches


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def process(data, count, output):
    fs, path = filesystem_for(data)
    shards = sorted(p for p in fs.find(path) if p.endswith(".parquet"))
    print("available", len(shards), flush=True)
    assert len(shards) >= count
    stats = Counter()
    seen = set()
    start = time.monotonic()
    dest_fs, dest = filesystem_for(output)
    if dest_fs.exists(dest):
        raise FileExistsError(dest)
    with dest_fs.open(dest, "wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as out:
        for i in range(count):
            shard = shards[(2 * i + 1) * len(shards) // (2 * count)]
            with fs.open(shard, "rb") as source:
                reader = pq.ParquetFile(source)
                for batch in reader.iter_batches(batch_size=64, columns=["repo_id", "commit_id", "files"]):
                    for row in batch.to_pylist():
                        stats["repo"] += 1
                        found = False
                        for parent, child, names, base, pf, cf in scan(row["files"], stats):
                            key = digest(str((parent, child, names, base)))
                            if key in seen:
                                continue
                            seen.add(key)
                            found = True
                            branches = intervention(parent, child, names, base)
                            record = dict(
                                id=key,
                                repo=row["repo_id"],
                                commit=row["commit_id"],
                                shard=shard,
                                files=[
                                    (digest(f["file_path"]), f["content_id"], f["detected_licenses"]) for f in [pf, cf]
                                ],
                                split="reserve" if int(digest(str(row["repo_id"]))[:8], 16) % 10 == 0 else "candidate",
                                branches=branches,
                            )
                            stats["pairs"] += 1
                            stats["two"] += int(len(base) == 2)
                            stats["cross"] += int(pf != cf)
                            stats["chars"] += sum(len(b["prompt"]) + len(str(b["answer"])) for b in branches)
                            out.write((json.dumps(record) + "\n").encode())
                        stats["productive"] += int(found)
            print(i, dict(stats), round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data")
    parser.add_argument("count", type=int)
    parser.add_argument("output")
    args = parser.parse_args()
    process(args.data, args.count, args.output)
