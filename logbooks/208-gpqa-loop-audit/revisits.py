# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Find three disjoint passages with shared phrasing. A retrieval aid for a masked reviewer."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from paired import ARMS, SEED
from rechecks import questions
from verdicts import joined, panel

WIDTH = 40
STRIDE = 10
FLOOR = 8


def triples(words: list[str]) -> set[tuple[str, str, str]]:
    return set(zip(words, words[1:], words[2:], strict=False))


def passages(text: str, prompt: str) -> tuple[int, list[str]]:
    """Max distinct shared trigrams above a floor. Ignore trigrams that occur in the question."""
    words = text.lower().split()
    blocked = triples(prompt.lower().split())
    grams = {i: triples(words[i : i + WIDTH]) - blocked for i in range(0, len(words) - WIDTH + 1, STRIDE)}
    previous = defaultdict(list)
    pairs = {}
    best, spans = FLOOR - 1, ()
    for k, bag in grams.items():
        neighbors = Counter(i for token in bag for i in previous[token] if k - i >= WIDTH)
        candidates = {i for i, n in neighbors.items() if n > best}
        pairs[k] = candidates
        for j in sorted(candidates):
            overlap = bag & grams[j]
            for i in sorted(pairs[j] & candidates):
                score = len(overlap & grams[i])
                if score > best:
                    best, spans = score, (i, j, k)
            if best == WIDTH - 2:
                break
        for token in bag:
            previous[token].append(k)
        if best == WIDTH - 2:
            break
    raw = text.split()
    return (best if spans else 0), [f"{i/len(raw):.0%} " + " ".join(raw[i : i + WIDTH]) for i in spans]


def annotate(scratch: Path, snapshots: Path, rows: list[dict]) -> None:
    task = questions(snapshots)
    for r in rows:
        r["score"] = 0
        if not r["nonempty"]:
            continue
        t = json.loads((scratch / "blind" / (r["blind_id"] + ".json")).read_text())["reason"]
        r["score"], r["pieces"] = passages(t, task[r["uid"]])


def diagnose(rows: list[dict]) -> None:
    complete = [r for r in rows if r["nonempty"]]
    shared = [r for r in complete if r["shared"]]
    disputed = [r for r in shared if r["dispute"]]
    print(
        "distinct questions, disagreements per question",
        len(set(r["question"] for r in shared)),
        sorted(Counter(r["question"] for r in disputed).values(), reverse=True),
    )
    print("elision", Counter((r["elided"], r["dispute"]) for r in shared))
    for k in (8, 12, 16, 24):
        matched = [r for r in shared if r["score"] >= k]
        print(k, "both/Qwen-only/GLM-only/neither", Counter((r["gl"], r["qw"]) for r in matched))
        print("all finished", Counter(r["arm"][3] for r in complete if r["score"] >= k))
    orig = {r["uid"]: r for r in rows if r["arm"] == ARMS[0]}
    new = [r for r in disputed if r["correct"] and r["arm"] == ARMS[-1]]
    print("disputed D passes vs original", Counter((orig[r["uid"]]["correct"], orig[r["uid"]]["capped"]) for r in new))
    print("D pass distinct questions", len({r["question"] for r in new}))
    common = [
        (orig[r["uid"]], r) for r in complete if r["arm"] == ARMS[-1] and orig[r["uid"]]["correct"] and r["correct"]
    ]
    for key in ("dispute", "qw", "score", "copies32", "copies64"):
        threshold = {"score": 12, "copies32": 3, "copies64": 3}.get(key, 1)
        subset = [(x, y) for x, y in common if max(x[key], y[key]) >= threshold]
        print("common passes with either", key, len(subset), "net", sum(y["tokens"] - x["tokens"] for x, y in subset))
    print(
        "D common-pass dispute diffs",
        sorted(r["tokens"] - orig[r["uid"]]["tokens"] for r in new if orig[r["uid"]]["correct"]),
    )
    for arm in ARMS:
        g = [r for r in shared if r["arm"] == arm and r["correct"]]
        n = sum(r["correct"] for r in complete if r["arm"] == arm)
        print(
            arm,
            "clear passes per 100, GLM sampling vs Qwen on same vs Qwen census",
            100 * n / 240 * np.mean([not r["gl"] for r in g]),
            100 * n / 240 * np.mean([not r["qw"] for r in g]),
            100 * sum(r["correct"] and not r["qw"] and r["arm"] == arm for r in complete) / 240,
        )
    for a in (ARMS[0], ARMS[1]):
        left, right = ([r for r in rows if r["arm"] == arm] for arm in (a, ARMS[-1]))
        draw = np.random.default_rng(SEED).integers(0, 80, (20000, 80))
        for key in ("qw", "repeat", "capped"):
            changes = np.array([int(y[key]) - int(x[key]) for x, y in zip(left, right, strict=True)]).reshape(-1, 3)
            print(
                "D minus",
                a,
                key,
                changes.sum(),
                np.percentile(100 * changes.mean(axis=1)[draw].mean(axis=1), [2.5, 97.5]),
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("verdicts", type=Path)
    parser.add_argument("--show", action="store_true", help="Local masked excerpts, for private review only")
    args = parser.parse_args()
    rows = joined(args.scratch, args.verdicts)
    audit = panel(rows)
    if args.show:
        annotate(args.scratch, args.snapshots, audit)
        for i, r in enumerate(audit, 1):
            print(i, r["score"], *r["pieces"], sep="\n")
        return
    annotate(args.scratch, args.snapshots, rows)
    diagnose(rows)


if __name__ == "__main__":
    main()
