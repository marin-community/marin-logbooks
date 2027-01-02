# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["chess==1.11.2","zstandard==0.25.0","tinycss2==1.5.1","tiktoken==0.14.0"]
# ///
"""Generate matched records and audit simple shortcuts on one source at a time."""
import argparse
import gzip
import json
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import games
import ledger
import styles
import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")
LEDGERS = {"flask", "ts", "cargo", "django"}


def token_count(text):
    return len(ENC.encode_ordinary(text))


def render(value):
    return json.dumps(value, separators=(",", ":")) if not isinstance(value, str) else value


def annotate(doc, metrics, hist):
    guesses = doc.pop("guesses")
    source = doc["source"]
    observed = render(doc["observed"])
    raw = doc["raw"]
    caption = (
        "Net by path and total" if source in LEDGERS else "Piece placement" if source == "lichess" else "Resolved style"
    )
    doc["execution"] = raw + "\n" + caption + "\n" + observed
    metrics["A"] += token_count(raw)
    metrics["B"] += token_count(doc["execution"])
    metrics["B_label"] += token_count(observed)
    branches = doc["branches"]
    assert len(branches) == 2 and branches[0]["answer"] != branches[1]["answer"]
    scores = Counter()
    for branch in branches:
        y = branch["answer"]
        if source in LEDGERS:
            k = len(y)
            # Blind to which savepoint was named. Undo exactly the last file on any rollback.
            entries = [(p, int(a), int(d)) for a, d, p in (line.split("\t") for line in raw.splitlines())]
            shortcut = ledger.snapshot(entries, k - int("ROLLBACK TO " in branch["prompt"]))
            # Verify the numbers and rollback target survive both prose renderings.
            starts = re.findall(r"Start ([\w./-]+) at \+(\d+)\.", branch["projection"])
            changes = re.findall(
                r"(?:Checkpoint|Take snapshot) (\w+)\. Deduct (\d+) from ([\w./-]+)\.", branch["projection"]
            )
            target = re.search(r"(?:Return to checkpoint|Restore snapshot) (\w+)\.", branch["projection"])
            assert [(p, int(x), int(d)) for (p, x), (_, d, q) in zip(starts, changes, strict=True) if q == p] == entries
            marks = re.findall(r"(?:Checkpoint|Take snapshot) (\w+)\.", branch["projection"])
            cut = marks.index(target[1])
            assert ledger.snapshot(entries, cut) == y
            values = [v for _, v, _ in y] + [y[0][2]]
        elif source == "lichess":
            # Copy the earlier piece placement.
            shortcut = guesses["nearest"]
            values = [y]
        else:
            # Give this oracle the normalized candidates and test whether priority alone selects them.
            shortcut = guesses["apply" if "!important" in branch["prompt"].split("Append stylesheet:")[-1] else "keep"]
            values = y
        for name, pred in {**guesses, "cue": shortcut}.items():
            scores[name] += int(pred == y)
            if source in LEDGERS:
                pred = [v for _, v, _ in pred] + [pred[0][2]]
            metrics["field_" + name] += sum(
                x == z for x, z in zip(values, pred if isinstance(pred, list) else [pred], strict=True)
            )
        metrics["fields"] += len(values)
        metrics["value_tokens"] += sum(token_count(str(x)) for x in values)
        for key, prompt, answer in [
            ("C", branch["prompt"], render(y)),
            ("D", branch["projection"], branch["projected"]),
        ]:
            metrics[key] += token_count(prompt + "\n" + answer)
            metrics[key + "_label"] += token_count(answer)
        metrics["restore"] += int(branch["restore"])
        metrics["ignore_needed"] += int(branch["ignored"])
        metrics["preserve"] += int(branch["survive"] > 0)
        hist["distance"][branch["distance"]] += 1
        hist["survive"][branch["survive"]] += 1
    for key, count in scores.items():
        metrics["correct_" + key] += count
        metrics["joint_" + key] += int(count == 2)
    for key, n in doc["features"].items():
        hist[key][n] += 1


def generate(args):
    counts = Counter()
    source = args.source
    start = time.perf_counter()
    if source in LEDGERS:
        stream = ledger.episodes(args.inputs, source, counts, args.limit)
    elif source == "lichess":
        stream = games.episodes(args.inputs, counts, args.limit)
    else:
        stream = styles.episodes(args.inputs, source, counts, args.limit, args.deps)
    directory = args.out
    directory.mkdir(exist_ok=True, parents=True)
    seen = set()
    metrics = defaultdict(Counter)
    hist = defaultdict(lambda: defaultdict(Counter))
    ids = defaultdict(set)
    with gzip.open(directory / f"{source}.jsonl.gz", "wt", compresslevel=3) as output:
        for doc in stream:
            split = doc["split"]
            key = games.digest(doc["raw"])
            if key in seen:
                counts["duplicates"] += 1
                continue
            seen.add(key)
            ids[split].add(doc["doc"])
            metrics[split]["pairs"] += 1
            doc["id"] = key
            annotate(doc, metrics[split], hist[split])
            print(json.dumps(doc, sort_keys=True), file=output)
    report = dict(
        seconds=time.perf_counter() - start,
        counts=counts,
        metrics=metrics,
        hist=hist,
        docs={k: len(v) for k, v in ids.items()},
        sqlite=sqlite3.sqlite_version,
    )
    (directory / f"{source}.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    print(source, counts, report["seconds"], [(s, m["pairs"], m["C"]) for s, m in metrics.items()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("source", choices=["bootstrap", "bulma", "cargo", "ts", "django", "flask", "lichess"])
    parser.add_argument("--limit", type=int, default=1000000)
    parser.add_argument("--deps", type=Path)
    generate(parser.parse_args())
