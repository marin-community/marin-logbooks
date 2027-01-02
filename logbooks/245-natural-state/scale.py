# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["chess==1.11.2","zstandard==0.25.0","tiktoken==0.14.0"]
# ///
"""Build additional C traces from disjoint months and repositories."""
import argparse
import gzip
import hashlib
import json
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

import games
import history

MONTHS = {
    "02": "c136acdf343293c45252906fee91e3b561fb26a936979f52dbe04bb649a2fd86",
    "03": "89da64fc3c1fe3bfd571d7f626232189f3259aa728b46ea81e5cb8f3fdb34b9e",
    "04": "11c795d3c81c49fa97cd958b0984c044410c78ad90f454ed08abb57ab7d00d52",
    "05": "f044607c9f565831524dbedfd474100c8604dba008600bfaf1b7a48ced74c17b",
}
REPOS = {
    "go": ("golang/go", "371ba8d4f3f1af045923d00f53984f48568b7818", "LICENSE"),
    "rails": ("rails/rails", "35ddff242799c28c5b5ab4c558c01f232f9f4ba5", "MIT-LICENSE"),
    "pandas": ("pandas-dev/pandas", "6bdb6ce33f38145a9141e272b76a86c9fb917c83", "LICENSE"),
    "numpy": ("numpy/numpy", "19f26db5eb625885d1eb63bf7de0070423ee2595", "LICENSE.txt"),
    "spark": ("apache/spark", "13759dbedef9a727fda3cee7a2c03af93cd8de5e", "LICENSE"),
    "runtime": ("dotnet/runtime", "ce3dd6339c1d9cf9ed5ed4860d9f6b7a91d0a9b2", "LICENSE.TXT"),
}


def git_source(root, out, name):
    project, sha, notice = REPOS[name]
    path = root / f"{name}.git"
    if not path.exists():
        subprocess.run(
            ["git", "clone", "--single-branch", "--no-tags", "--bare", f"https://github.com/{project}.git", str(path)],
            check=True,
        )
    git = ["git", "-C", str(path)]
    for file in [notice, *(["NOTICE"] if name == "spark" else [])]:
        (out / f"{name}-{file}").write_bytes(subprocess.check_output([*git, "show", f"{sha}:{file}"]))
    start = time.perf_counter()
    with (root / f"{name}.log").open("wb") as output:
        subprocess.run(
            [
                *git,
                "log",
                "--first-parent",
                "--no-renames",
                "--no-ext-diff",
                "--no-textconv",
                "--numstat",
                "--format=@%H",
                sha,
            ],
            stdout=output,
            check=True,
        )
    print(name, "extraction", time.perf_counter() - start, flush=True)
    history.generate(root, out, name, 1000000)


def game_shard(task):
    root, out, month, start, limit = task
    stats = Counter()
    then = time.perf_counter()
    name = f"2013-{month}"
    with gzip.open(out / f"{name}-{start}.jsonl.gz", "wt", compresslevel=2) as stream:
        for d in games.episodes(root, stats, limit, name + ".zst", start):
            if d["split"] != "train":
                stats["held"] += 1
                continue
            key = games.digest(d["raw"])
            b = d["branches"][int(key[:8], 16) % 2]
            text = b["prompt"] + "\n" + b["answer"]
            label = history.size(b["answer"])
            assert d["observed"] and d["branches"][0]["answer"] != d["branches"][1]["answer"]
            print(
                json.dumps(
                    dict(
                        id=key,
                        doc=d["doc"],
                        group=d["group"],
                        text=text,
                        tokens=history.size(text),
                        label=label,
                        restore=b["restore"],
                        month=name,
                    )
                ),
                file=stream,
            )
            stats["written"] += 1
    stats["seconds"] = time.perf_counter() - then
    (out / f"{name}-{start}.json").write_text(json.dumps(stats, sort_keys=True))
    print(name, start, stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("source", choices=["games", *REPOS])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.source == "games":
        tasks = []
        for month, sha in MONTHS.items():
            file = args.inputs / f"2013-{month}.zst"
            if not file.exists():
                urlretrieve(
                    f"https://database.lichess.org/standard/lichess_db_standard_rated_2013-{month}.pgn.zst", file
                )
            assert hashlib.sha256(file.read_bytes()).hexdigest() == sha
            for pos in range(0, 125000, 25000):
                tasks.append((args.inputs, args.out, month, pos, 25000))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(game_shard, tasks))
    else:
        git_source(args.inputs, args.out, args.source)
