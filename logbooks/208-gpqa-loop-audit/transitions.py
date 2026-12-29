# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check GPQA transition sensitivity and compare independent loop measurements."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from paired import ARMS, GPQA, SEED, load_rows
from scipy.stats import hypergeom


def extremes(left: list[dict], right: list[dict], source: str, target: str) -> None:
    """Obtain sharp transition bounds over permutations within each question."""
    assert len(left) == len(right) == 240
    assert all(a["uid"] == b["uid"] for a, b in zip(left, right, strict=True))
    lo = hi = actual = 0
    for i in range(0, 240, 3):
        before = left[i : i + 3]
        after = right[i : i + 3]
        assert len({r["question"] for r in before + after}) == 1
        values = [
            sum(a[source] and b[target] for a, b in zip(before, perm, strict=True))
            for perm in itertools.permutations(after)
        ]
        lo += min(values)
        hi += max(values)
        actual += values[0]
    print(source, "->", target, "actual, min, max", actual, lo, hi)


def limits(report: dict, records: list[dict]) -> None:
    """Simultaneous conservative finite-population intervals for the original judge."""
    groups = []
    for arm in ARMS[::2]:
        for bench, b in report["arms"][arm]["per_benchmark"].items():
            for group, size in b["pop_counts"].items():
                rows = [
                    x["final_label"] for x in records if (x["arm"], x["benchmark"], x["stratum"]) == (arm, bench, group)
                ]
                counts = Counter(rows)
                k = counts["strict_loop"] + counts["rambling_loop"]
                groups.append((arm, bench, b["n_pop"], size, len(rows), k, counts["error"]))
    uncertain = sum(n < size for _, _, _, size, n, _, _ in groups)
    alpha = 0.05 / (2 * uncertain)
    bounds = np.zeros((2, 2))
    for arm, _bench, pop, size, n, k, err in groups:
        # Allow every failed judgment to go either way. For a census only those errors are uncertain.
        possibilities = np.arange(size + 1)
        lower = min(possibilities[hypergeom.sf(k - 1, size, possibilities, n) >= alpha])
        upper = max(possibilities[hypergeom.cdf(k + err, size, possibilities, n) >= alpha])
        weights = np.array([1 / (4 * pop), 1 / 560])
        bounds += np.outer(weights, [lower, upper] if arm == ARMS[-1] else [-upper, -lower])
    print("simultaneous two-sided, unsaturated strata", uncertain, "macro, pooled", bounds)


def study(records: list[dict], trials: list[dict], blind: list[dict]) -> None:
    other = {(v["arm"], v["uid"]): v["final_label"] for v in records if v["benchmark"] == GPQA}
    judge = {v["blind_id"]: v["label"] for v in blind}
    if blind:
        assert len(judge) == len(blind) == len(trials) == 720
        print("input tokens and shorter windows", sum(v["tokens"] for v in blind), sum(v["short"] for v in blind))
    table = {}
    for arm in ARMS:
        rows = [r for r in trials if r["arm"] == arm]
        table[arm] = rows
        print(arm)
        for r in rows:
            r["exact"] = bool(r["period"])
            r["miss"] = not r["correct"]
            r["other"] = other.get((arm, r["uid"]))
            if blind:
                r["label"] = judge[r["blind_id"]]
                r["strict"] = r["label"] == "strict_loop"
                r["ramble"] = r["label"] == "rambling_loop"
                r["flagged"] = r["strict"] or r["ramble"]
                r["clear"] = not r["flagged"]
                r["state"] = "clear" if r["clear"] else r["label"]
                r["clean_pass"] = r["clear"] and r["correct"]
        exact = [r for r in rows if r["exact"]]
        print(
            "median dominant onset, stopped at limit",
            np.median([r["onset"] for r in exact]),
            sum(r["capped"] for r in exact),
        )
        print("questions by # correct", Counter(sum(x["correct"] for x in rows[i : i + 3]) for i in range(0, 240, 3)))
        if blind:
            print("blind labels", Counter((r["label"], r["correct"]) for r in rows))
            print("GLM comparison", Counter((r["other"], r["state"]) for r in rows if r["other"]))
            print("exact vs blind", Counter(r["label"] for r in exact))
            print("repeated vs blind", Counter(r["label"] for r in rows if (r["copies64"] or 0) >= 3))
    for i, j in ((0, 2), (1, 2), (0, 1)):
        left, right = table[ARMS[i]], table[ARMS[j]]
        print(ARMS[i], "->", ARMS[j])
        for x, y in (("exact", "correct"), ("miss", "correct"), ("correct", "miss"), ("correct", "exact")):
            extremes(left, right, x, y)
        if not blind:
            continue
        for x, y in (("strict", "clear"), ("strict", "ramble"), ("clear", "flagged")):
            extremes(left, right, x, y)
        pairs = list(zip(left, right, strict=True))
        print("transition", Counter((a["state"], b["state"], b["correct"]) for a, b in pairs))
        print("correctness conditioned", Counter((a["correct"], b["correct"], b["label"]) for a, b in pairs))
        print(
            "recovered with long tail",
            Counter(b["label"] for a, b in pairs if not a["correct"] and b["correct"] and (b["after"] or 0) >= 1024),
        )
        print("baseline exact ->", Counter((b["state"], b["correct"]) for a, b in pairs if a["exact"]))
        draws = np.random.default_rng(SEED).integers(0, 80, (20000, 80))
        for name in ("strict", "ramble", "flagged", "clean_pass"):
            ds = np.array([int(b[name]) - int(a[name]) for a, b in pairs]).reshape(80, 3).mean(axis=1)
            print(name, ds.mean(), np.percentile(ds[draws].mean(axis=1), [2.5, 97.5]))
    if blind:
        overlap = [r for r in trials if r["other"] and r["other"] != "error"]
        print(
            "overlap",
            len(overlap),
            "3-way agreement",
            sum(r["other"] == ("no_loop" if r["clear"] else r["state"]) for r in overlap),
        )
        print("overlap binary", Counter((r["other"] != "no_loop", r["flagged"]) for r in overlap))
        print("overlap by label", Counter((r["other"], r["state"]) for r in overlap))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("features", type=Path)
    parser.add_argument("verdicts", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--blind", type=Path)
    args = parser.parse_args()
    records = load_rows(args.verdicts)
    limits(json.loads(args.report.read_text()), records)
    study(records, load_rows(args.features), load_rows(args.blind) if args.blind else [])


if __name__ == "__main__":
    main()
