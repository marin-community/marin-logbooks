# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0"]
# ///
"""Export one branch per origin per treatment. Never concatenate treatment arms."""
import argparse
import gzip
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path

from history import ENC, QUERY, TOTAL, UPDATE, expected


def observed(rows):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE delta(path TEXT PRIMARY KEY, net INTEGER)")
        db.executemany(UPDATE, [(p, a - d) for _, p, a, d in rows])
        y = db.execute(QUERY).fetchall()
        y.append(("TOTAL", db.execute(TOTAL).fetchone()[0]))
        assert y == expected(rows)
        return "\n".join(f"{p}\t{v}" for p, v in y)


def documents(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def render(answer):
    return answer if isinstance(answer, str) else json.dumps(answer, separators=(",", ":"))


def export(out):
    seen = set()
    prompts = set()
    reserved = set()
    for path in (out / "diagnostic").glob("*.jsonl.gz"):
        if "full" in path.name:
            continue
        for doc in documents(path):
            seen.add(doc["id"])
            reserved.update(doc.get("commits", []))
            prompts.update(b["prompt"] for b in doc["branches"])
    suite = sorted(documents(out / "diagnostic/flask-history.jsonl.gz"), key=lambda x: x["id"])[:64]
    with gzip.open(out / "suite/history.jsonl.gz", "wt") as writer:
        for doc in suite:
            print(json.dumps(doc, sort_keys=True), file=writer)
    stats = {}
    for family, sources in [
        ("css", ["bootstrap"]),
        ("games", ["lichess"]),
        ("history", ["cargo-history", "ts-history", "django-history"]),
    ]:
        counts = Counter()
        used = set()
        with ExitStack() as stack:
            writers = {}
            for arm in "ABCD":
                path = out / "text" / arm
                path.mkdir(exist_ok=True, parents=True)
                writers[arm] = stack.enter_context(gzip.open(path / f"{family}.jsonl.gz", "wt"))
            for source in sources:
                for d in documents(out / "train" / f"{source}.jsonl.gz"):
                    assert d["split"] == "train"
                    assert d["id"] not in seen
                    seen.add(d["id"])
                    for b in d["branches"]:
                        assert b["prompt"] not in prompts
                    branch = d["branches"][int(d["id"][:8], 16) % 2]
                    if family == "history":
                        commits = set(d["commits"])
                        assert not commits & (used | reserved)
                        used.update(commits)
                        rows = [("", p, int(a), int(r)) for a, r, p in (s.split("\t") for s in d["raw"].splitlines())]
                        execution = d["raw"] + "\nNet line changes by path and total\n" + observed(rows)
                        final = branch["projected"]
                        for b in d["branches"]:
                            k = len(rows) - 1 - b["distance"]
                            kept = {p for _, p, _, _ in rows[:k]}
                            removed = {p for _, p, _, _ in rows[k:-1]}
                            counts["restored_existing"] += bool(kept & removed)
                            counts["signed_total_nonzero"] += b["answer"][-1][1] != 0
                    else:
                        execution = d["execution"]
                        final = render(branch["answer"])
                    texts = dict(
                        A=d["raw"],
                        B=execution,
                        C=branch["prompt"] + "\n" + final,
                        D=branch["projection"] + "\n" + branch["projected"],
                    )
                    counts["documents"] += 1
                    counts["restore"] += int(branch["restore"])
                    for arm, text in texts.items():
                        counts[arm] += len(ENC.encode_ordinary(text))
                        print(json.dumps(dict(id=d["id"], text=text)), file=writers[arm])
            counts["commit_count"] = len(used)
        stats[family] = counts
    print(stats)
    (out / "text.json").write_text(json.dumps(stats, sort_keys=True, indent=2))
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (out / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n" for p in files)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    export(parser.parse_args().out)
