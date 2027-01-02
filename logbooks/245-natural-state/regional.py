# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0","tinycss2==1.4.0","polib==1.2.0"]
# ///
"""Disjoint locale families for a follow-up priority and withdrawal diagnostic."""
import gzip
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import catalogs
import tiktoken


def display(value):
    return json.dumps(value, ensure_ascii=False)


def matched(local, base, language, region, family, seed):
    keys = list(local)
    lines = [name + " " + display(contents) for name, contents in [(region, local), (language, base)]]
    if seed % 2:
        lines.reverse()
    branches = []
    for j in range(2):
        withdraw = keys[j if family == "scope" else (seed // 2) % 2]
        remaining = {k: v for k, v in local.items() if k != withdraw}
        first, second = (language, region) if j == 1 and family == "priority" else (region, language)
        choices = {language: catalogs.catalog(base), region: catalogs.catalog(remaining)}
        choices[first].add_fallback(choices[second])
        answer = [choices[first].gettext(k) for k in keys]
        assert answer == [base[k] if k == withdraw or first == language else local[k] for k in keys]
        prompt = (
            f"Use {first} first and {second} only for missing entries. Load order has no effect.\n"
            + "\n".join(lines)
            + f"\nWithdraw just {display(withdraw)} from {region}.\nRender {display(keys)} in order."
        )
        branches.append(dict(prompt=prompt, answer=answer))
    assert branches[0]["answer"] != branches[1]["answer"]
    return branches


def collect(root):
    git = ["git", "-C", str(root / "input/django.git")]
    paths = set(subprocess.check_output([*git, "ls-tree", "-r", "--name-only", catalogs.TIP]).decode().splitlines())
    reserved = set()
    candidates = []
    for path in sorted(paths):
        if not path.startswith("django/") or "/locale/" not in path or not path.endswith(".mo"):
            continue
        locale = path.split("/")[-3]
        language = locale.split("_")[0]
        source = path.replace("/" + locale + "/", "/" + language + "/")
        if source == path or source not in paths:
            continue
        reserved.add(language)
        a, b = [
            catalogs.messages(subprocess.check_output([*git, "show", catalogs.TIP + ":" + p])) for p in [path, source]
        ]
        keys = sorted(k for k in a.keys() & b.keys() if a[k] != b[k])
        for x, y in zip(keys[::2], keys[1::2], strict=False):
            if len({a[x], a[y], b[x], b[y]}) != 4:
                continue
            digest = hashlib.sha256(display([path, x, y]).encode()).hexdigest()
            candidates.append(
                (digest, path, source, language, locale, {k: a[k] for k in [x, y]}, {k: b[k] for k in [x, y]})
            )
    print("candidates", len(candidates), "reserved", sorted(reserved))
    seen = set()
    chosen = []
    for item in sorted(candidates):
        if seen.intersection(item[-1]):
            continue
        seen.update(item[-1])
        chosen.append(item)
        if len(chosen) == 128:
            break
    print("distinct", len(chosen))
    suite = root / "regional/out/suite"
    suite.mkdir(parents=True, exist_ok=True)
    n = min(64, len(chosen) // 2)
    for i, family in enumerate(["priority", "scope"]):
        with gzip.open(suite / f"{family}.jsonl.gz", "wt") as dest:
            for digest, path, source, language, locale, local, base in chosen[i : 2 * n : 2]:
                pair = matched(local, base, language, locale, family, int(digest, 16))
                dest.write(
                    json.dumps(dict(split="diagnostic", revision=catalogs.TIP, paths=[path, source], branches=pair))
                    + "\n"
                )
    enc = tiktoken.get_encoding("cl100k_base")
    counts = Counter()
    with gzip.open(root / "catalogs.jsonl.gz") as stream, gzip.open(root / "catalog-train.jsonl.gz", "wt") as dest:
        for line in stream:
            row = json.loads(line)
            if row["path"].split("/")[-3].split("_")[0] in reserved:
                counts["locale"] += 1
                continue
            keys = json.loads(row["branches"][0]["prompt"].rsplit("\nRender ", 1)[1])
            if seen.intersection(keys):
                counts["key"] += 1
                continue
            counts["pairs"] += 1
            counts["tokens"] += len(enc.encode_ordinary(row["text"]))
            counts["target"] += len(enc.encode_ordinary(row["text"].splitlines()[-1]))
            dest.write(line.decode())
    print(counts)


if __name__ == "__main__":
    collect(Path(sys.argv[1]))
