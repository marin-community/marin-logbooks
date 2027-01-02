# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["tiktoken==0.14.0"]
# ///
"""Alternative to single-commit examples. Group disjoint sequences and restore a named prefix."""
import argparse
import gzip
import hashlib
import json
import random
import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")
QUERY = "SELECT path, net FROM delta ORDER BY path;"
TOTAL = "SELECT sum(net) FROM delta;"
UPDATE = "INSERT INTO delta VALUES(?,?) ON CONFLICT(path) DO UPDATE SET net=net+excluded.net;"


def histories(path, held, stats):
    blocks = re.split("^@", path.read_text(), flags=re.M)[1:]
    history = []
    for block in reversed(blocks):
        stats["commits"] += 1
        sha, *lines = block.strip().splitlines()
        rng = random.Random(sha)
        changes = []
        for line in lines:
            if not line:
                continue
            a, d, p = line.split("\t")
            if a.isdigit() and int(a) != int(d) and re.fullmatch(r"[A-Za-z0-9_./-]{2,100}", p):
                changes.append((sha, p, int(a), int(d)))
        if changes:
            stats["eligible_commits"] += 1
        history.extend(rng.sample(changes, min(len(changes), 3)))
        if len(history) >= (11 if held else 5):
            yield history
            history = []


def expected(events):
    result = Counter()
    for _, path, plus, minus in events:
        result[path] += plus - minus
    return [*sorted(result.items()), ("TOTAL", sum(result.values()))]


def solve(db, events, marks, cut):
    commands = ["CREATE TABLE delta(path TEXT PRIMARY KEY, net INTEGER);", "BEGIN;"]
    for i, ((_, path, adds, drops), mark) in enumerate(zip(events, marks, strict=True)):
        if i == len(events) - 1:
            commands.append(f"ROLLBACK TO {marks[cut]};")
        else:
            commands.append(f"SAVEPOINT {mark};")
        # Only validated ASCII paths from histories can enter the serialized SQL.
        commands.append(UPDATE.replace("?,?", f"'{path}',{adds}-{drops}"))
    commands.extend(["COMMIT;", QUERY, TOTAL])
    for sql in commands[:-2]:
        db.execute(sql)
    rows = db.execute(QUERY).fetchall()
    rows.append(("TOTAL", db.execute(TOTAL).fetchone()[0]))
    db.execute("DROP TABLE delta;")
    assert rows == expected([*events[:cut], events[-1]])
    return "\n".join(commands), rows


def size(text):
    return len(ENC.encode_ordinary(text))


def generate(root, out, source, limit):
    start = time.perf_counter()
    stats = Counter()
    held = source == "flask"
    split = "diagnostic" if held else "train"
    seen = set()
    paths = set()
    destination = out / split / f"{source}-history.jsonl.gz"
    destination.parent.mkdir(exist_ok=True, parents=True)
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db, gzip.open(destination, "wt") as output:
        for events in histories(root / f"{source}.log", held, stats):
            stats["candidate"] += 1
            if len({p for _, p, _, _ in events}) < 3:
                stats["few_paths"] += 1
                continue
            n = len(events)
            rng = random.Random(events[0][0])
            marks = rng.sample(
                "audit draft compile lint build integrate beta sync unit test staging final docs fix".split(), n
            )
            cuts = rng.sample(range(1, n - 1), 2)
            selected = [[*events[:k], events[-1]] for k in cuts]
            # Require a changed total and an exact surviving independent file balance on both sides.
            if expected(selected[0])[-1] == expected(selected[1])[-1] or events[-1][1] in {e[1] for e in events[:-1]}:
                stats["coupled_or_same_total"] += 1
                continue
            raw = "\n".join(f"{a}\t{d}\t{p}" for _, p, a, d in events)
            key = hashlib.sha256(raw.encode()).hexdigest()
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            paths.add(tuple(x[1] for x in events))
            branches = []
            compact = [f"{mark}\t{a}\t{d}\t{p}" for mark, (_, p, a, d) in zip(marks, events, strict=True)]
            for cut in cuts:
                sql, answer = solve(db, events, marks, cut)
                tail = compact[-1].split("\t", 1)[1]
                instruction = (
                    "Accumulate additions minus deletions per path from zero. Save before each row. "
                    "Keep zero balances for touched paths only.\n"
                    if not held
                    else "Track net lines by filename. Take each snapshot before applying its row. "
                    "Include touched files even at zero.\n"
                )
                intro = "Checkpoint\tAdded\tRemoved\tPath\n"
                closing_line = "Sort by path, then give TOTAL."
                body = "\n".join(compact[:-1])
                prose = f"{instruction}{intro}{body}\nRestore {marks[cut]}. Then apply:\n{tail}\n{closing_line}"
                # Round trip the visible projection independently, including the boundary and final update.
                text = prose.split(intro)[1]
                visible, target = text.split("\nRestore ")
                mark, tailtext = target.split(". Then apply:\n")
                prefix = visible.splitlines()
                stop = [s.split("\t")[0] for s in prefix].index(mark)
                replay = [s.split("\t", 1)[1] for s in prefix[:stop]]
                replay.append(tailtext.splitlines()[0])
                assert expected([("", p, int(a), int(d)) for a, d, p in (s.split("\t") for s in replay)]) == answer
                label = "\n".join(f"{p}\t{x}" for p, x in answer)
                branches.append(
                    dict(
                        prompt=sql,
                        answer=answer,
                        projection=prose,
                        projected=label,
                        restore=True,
                        survive=1,
                        distance=n - 1 - cut,
                    )
                )
                stats["C"] += size(sql + "\n" + label)
                stats["D"] += size(prose + "\n" + label)
                stats["label"] += size(label)
                stats["value"] += sum(size(str(x)) for _, x in answer)
                stats["last_undo"] += int(answer == expected([*events[:-2], events[-1]]))
                stats["apply"] += int(answer == expected(events))
                stats[f"cut_{cut}"] += 1
            assert branches[0]["answer"] != branches[1]["answer"]
            stats["pairs"] += 1
            stats["events"] += n
            stats["repeated_path"] += int(len({e[1] for e in events}) < n)
            doc = dict(
                id=key,
                source=source,
                split=split,
                commits=[s for s, _, _, _ in events],
                raw=raw,
                branches=branches,
                features=dict(
                    depth=n - 1,
                    assignments=n,
                    bindings=len({e[1] for e in events}),
                    dependency=1,
                    authority=1,
                    updates=max(Counter(e[1] for e in events).values()) - 1,
                ),
            )
            print(json.dumps(doc, sort_keys=True), file=output)
            if stats["pairs"] >= limit:
                break
    stats["path_sequences"] = len(paths)
    stats["seconds"] = time.perf_counter() - start
    print(source, stats)
    (out / f"{source}-history.json").write_text(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int, default=1000000)
    args = parser.parse_args()
    for project in ["cargo", "django", "ts", "flask"]:
        generate(args.inputs, args.out, project, args.limit)
