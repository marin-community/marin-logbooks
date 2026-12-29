# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reconcile the saved #203 verdicts against all matched GPQA trials. Print aggregates only."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

ARMS = ("arm0-baseline", "armC-brake-boost", "armD-pushpull-L46")
GPQA = "gpqa-diamond"
SEED = 20261229
STRATA = ("length_or_timeout", "failed_non_len", "passed")


def load_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def labels(rows: list[dict], arm: str) -> dict[str, str]:
    return {v["uid"]: v["final_label"] for v in rows if v["benchmark"] == GPQA and v["arm"] == arm}


def stratum(r: dict) -> str:
    return "length_or_timeout" if r["capped"] else ("passed" if r["correct"] else "failed_non_len")


def sampling_order(rows: list[dict], arm: str) -> dict[str, list[str]]:
    """The original sampler shuffles each group once, independently of the budget."""
    order = {s: [] for s in STRATA}
    for r in sorted(rows, key=lambda z: (z["question"], z["trial"])):
        order[stratum(r)].append(r["uid"])
    rng = random.Random(f"{SEED}:{arm}:{GPQA}")
    for v in order.values():
        rng.shuffle(v)
    return order


def summaries(report: dict) -> None:
    """Report the two estimands from the saved five-decimal family rates."""
    for arm, item in report["arms"].items():
        values = list(item["per_benchmark"].values())
        for field in ("strict_rate", "rambling_rate", "any_loop_rate"):
            rates = [b[field] for b in values]
            print(
                arm[3], field, "macro / pooled", np.mean(rates), np.average(rates, weights=[b["n_pop"] for b in values])
            )


def count_bound(report: dict, j0: list[dict], jd: list[dict]) -> None:
    """Bound the excess GPQA flags needed for a reversal, fixing all other benchmarks."""
    orig, _, edit = ARMS
    a, b = (report["arms"][arm]["per_benchmark"] for arm in (orig, edit))
    diffs = {k: a[k]["any_loop_rate"] - b[k]["any_loop_rate"] for k in a if k != GPQA}
    thresholds = [240 * sum(diffs.values()), sum(a[k]["n_pop"] * d for k, d in diffs.items())]
    # Lower bound on baseline flags. Give every unjudged baseline answer the benefit of the doubt.
    base = sum(x["final_label"] != "no_loop" for x in j0)
    nonpass = [x for x in jd if x["stratum"] != "passed"]
    assert len(nonpass) == 41 and all(x["final_label"] != "error" for x in j0 + jd)
    failures = sum(x["final_label"] != "no_loop" for x in nonpass)
    passes = [x for x in jd if x["stratum"] == "passed"]
    observed = sum(x["final_label"] != "no_loop" for x in passes)
    print("baseline lower, edited nonpasses flagged, pass sample", base, failures, len(passes), observed)
    for threshold in thresholds:
        cutoff = int(np.floor(threshold)) + 1
        needed = base + cutoff - failures
        print(
            "threshold, minimum excess, minimum D pass flags, tail",
            threshold,
            cutoff,
            needed,
            hypergeom.cdf(observed, 199, needed, len(passes)),
        )


def describe(arm: str, rows: list[dict], judged: list[dict]) -> None:
    verdicts = [x for x in judged if x["arm"] == arm]
    lookup = {x["uid"]: x for x in rows}
    assert len(lookup) == 240 and len(verdicts) == len(labels(verdicts, arm)) == 70
    for v in verdicts:
        r = lookup[v["uid"]]
        assert (v["stratum"], v["passed"], v["approx_tokens"]) == (stratum(r), r["correct"], r["tokens"])
    order = sampling_order(rows, arm)
    print("\nArm", arm)
    for name, uids in order.items():
        current = [v for v in verdicts if v["stratum"] == name]
        assert [v["uid"] for v in current] == uids[: len(current)]
        print(name, len(uids), "judged", len(current), Counter(v["final_label"] for v in current))
        if name == "passed":
            print(
                "first 5 versus subsequent",
                Counter(x["final_label"] for x in current[:5]),
                Counter(x["final_label"] for x in current[5:]),
            )
    for field in (
        "correct",
        "capped",
        "stop",
        "token_source",
        "nonempty",
        "extraction_matches",
        "box",
        "score_in_judge",
        "explicit_target_in_judge",
    ):
        print(field, Counter(x[field] for x in rows))
    print(
        "exact",
        sum(bool(r["period"]) for r in rows),
        "boxed flips",
        Counter((r["correct"], r["box_correct"]) for r in rows),
    )
    print("tokens, median, p90", sum(x["tokens"] for x in rows), np.percentile([x["tokens"] for x in rows], [50, 90]))
    complete = [r for r in rows if r["nonempty"]]
    print("first marker in completed", Counter(r["early"] for r in complete))
    print("after marker p50 p90", np.percentile([r["after"] for r in complete if r["after"] is not None], [50, 90]))


def pair(rows: dict[str, list[dict]], judged: list[dict], arm1: str, arm2: str) -> None:
    """Resample questions, keeping all repeated draws and both models together."""
    left, right = rows[arm1], rows[arm2]
    print("\n", arm2, "minus", arm1)
    assert len({r["question"] for r in left}) == 80
    assert all((a["uid"], a["prompt"]) == (b["uid"], b["prompt"]) for a, b in zip(left, right, strict=True))
    assert all(len({x["question"] for x in left[i : i + 3]}) == 1 for i in range(0, 240, 3))
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, 80, (20000, 80))
    for field in ("correct", "period", "capped", "tokens"):
        v = np.array([[r[field] if field == "tokens" else int(bool(r[field])) for r in arm] for arm in (left, right)])
        ds = (v[1] - v[0]).reshape(80, 3).mean(axis=1)
        print(
            field,
            "delta, 95% limits",
            ds.mean(),
            np.percentile(ds[draws].mean(axis=1), [2.5, 97.5]),
            "questions up, down, tied",
            (ds > 0).sum(),
            (ds < 0).sum(),
            (ds == 0).sum(),
        )
        if field != "tokens":
            print("transitions", Counter(zip(v[0].tolist(), v[1].tolist(), strict=True)))
    for passed in [(1, 1), (0, 1), (1, 0), (0, 0)]:
        pairs = [(a, b) for a, b in zip(left, right, strict=True) if (a["correct"], b["correct"]) == passed]
        print(passed, len(pairs), "exact changes", Counter((bool(a["period"]), bool(b["period"])) for a, b in pairs))
        print(
            "token totals, medians",
            [(sum(r[i]["tokens"] for r in pairs), np.median([r[i]["tokens"] for r in pairs])) for i in (0, 1)],
        )
        print("early marker", Counter(b["early"] for a, b in pairs))
    x, y = labels(judged, arm1), labels(judged, arm2)
    common = x.keys() & y.keys()
    print("intersect", len(common), Counter((x[k], y[k]) for k in common))
    print("exact to judged", Counter(y.get(a["uid"], "unseen") for a in left if a["period"]))
    print(
        "judged among recoveries",
        Counter(
            y.get(a["uid"], "unseen") for a, b in zip(left, right, strict=True) if not a["correct"] and b["correct"]
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trials", type=Path)
    parser.add_argument("verdicts", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    trials = load_rows(args.trials)
    records = load_rows(args.verdicts)
    report = json.loads(args.report.read_text())
    assert len(records) == len({(v["arm"], v["benchmark"], v["uid"]) for v in records}) == 840
    for arm in ARMS:
        for bench, b in report["arms"][arm]["per_benchmark"].items():
            part = [v for v in records if (v["arm"], v["benchmark"]) == (arm, bench)]
            assert Counter(x["final_label"] for x in part) == b["raw_counts"]
            for target, field in (
                ("strict_loop", "strict_rate"),
                ("rambling_loop", "rambling_rate"),
                ("any", "any_loop_rate"),
            ):
                total = 0.0
                for name, n in b["pop_counts"].items():
                    sample = [x for x in part if x["stratum"] == name and x["final_label"] != "error"]
                    assert sample or not n
                    if sample:
                        count = sum(
                            v["final_label"] != "no_loop" if target == "any" else v["final_label"] == target
                            for v in sample
                        )
                        total += n * count / len(sample)
                assert abs(total / b["n_pop"] - b[field]) <= 0.0000051
    summaries(report)
    judged = [v for v in records if v["benchmark"] == GPQA]
    count_bound(report, *[[v for v in judged if v["arm"] == a] for a in ARMS[::2]])
    by_arm = {arm: [r for r in trials if r["arm"] == arm] for arm in ARMS}
    for arm, rows in by_arm.items():
        describe(arm, rows, judged)
    for a, b in ((0, 2), (0, 1), (1, 2)):
        pair(by_arm, judged, ARMS[a], ARMS[b])


if __name__ == "__main__":
    main()
