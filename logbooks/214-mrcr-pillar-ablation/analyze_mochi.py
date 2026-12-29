"""Recompute the Mochi MRCR leave-one-pillar-out tables from per-question scores.

    python analyze_mochi.py SCORES_DIR [--check mochi-readout.json]

SCORES_DIR holds one `<arm>-<mode>-<length>.json` per run, with arm in ARMS, mode `nothink` or `think`, and
length `mrcr-32k` or `mrcr-65k`. Each file has an `items` list with one entry per question: `source` (question id),
`stop_reason`, `metrics.accuracy` (0 to 1, missing for a failed submission) and `blank` (empty final answer).
The scores are not in this repository; the notebook lists the result path of every run.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ("control", "all3", "p2-p3", "p1-p2", "p1-p3")
PAIR_ARMS = ("p1-p2", "p1-p3", "p2-p3")
LENGTHS = {"mrcr-32k": 602, "mrcr-65k": 901}
RESAMPLES, CHUNK = 100_000, 1000


def load(scores_dir):
    runs = {}
    for arm in ARMS:
        for mode in ("nothink", "think"):
            for length, count in LENGTHS.items():
                items = json.loads((scores_dir / f"{arm}-{mode}-{length}.json").read_text())["items"]
                runs[arm, mode, length] = {item["source"]: item for item in items}
                assert len(items) == len(runs[arm, mode, length]) == count
    return runs


def score(item):
    return item["metrics"].get("accuracy", 0.0)


def paired(runs, a, b, mode, lengths, delta):
    """Average `delta(item_a, item_b)` over the lengths at which each question appears."""
    values = defaultdict(list)
    for length in lengths:
        left, right = runs[a, mode, length], runs[b, mode, length]
        assert left.keys() == right.keys()
        for source in left:
            values[source].append(delta(left[source], right[source]))
    return {source: float(np.mean(v)) for source, v in values.items()}


def contrasts(runs):
    """Differences with nominal 95% intervals from one joint bootstrap over question sources."""
    names, columns = [], []
    for mode in ("nothink", "think"):
        for arm in PAIR_ARMS:
            for a, b in (("all3", arm), (arm, "control")):
                for label, lengths in (("pooled", tuple(LENGTHS)), *((n, (n,)) for n in LENGTHS)):
                    names.append(f"{a} - {b} | {mode} | {label}")
                    columns.append(paired(runs, a, b, mode, lengths, lambda x, y: score(x) - score(y)))
    sources = sorted({source for column in columns for source in column})
    present = np.array([[source in column for column in columns] for source in sources], dtype=float)
    values = np.array([[column.get(source, 0.0) for column in columns] for source in sources])
    rng, draws = np.random.default_rng(0), []
    for _ in range(RESAMPLES // CHUNK):
        picks = rng.integers(0, len(sources), (CHUNK, len(sources)))
        weights = np.stack([np.bincount(row, minlength=len(sources)) for row in picks]).astype(float)
        draws.append((weights @ values) / (weights @ present))
    low, high = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    means = values.sum(0) / present.sum(0)
    return {name: (means[i], low[i], high[i]) for i, name in enumerate(names)}


def blank_split(runs, a, b):
    """Split the pooled thinking-on difference by which final answers were blank."""
    parts = {}
    for name, blank_a, blank_b in (
        ("both blank", True, True),
        (f"only {a} blank", True, False),
        (f"only {b} blank", False, True),
        ("neither blank", False, False),
    ):

        def delta(x, y, blanks=(blank_a, blank_b)):
            return (score(x) - score(y)) * ((x["blank"], y["blank"]) == blanks)

        parts[name] = np.mean(list(paired(runs, a, b, "think", LENGTHS, delta).values()))
    bound = paired(runs, a, b, "think", LENGTHS, lambda x, y: score(x) - (1.0 if y["blank"] else score(y)))
    parts[f"bound: every {b} blank scored 1"] = np.mean(list(bound.values()))
    return parts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scores_dir", type=Path)
    parser.add_argument("--check", type=Path, help="audited readout to compare every score and contrast with")
    args = parser.parse_args()
    runs = load(args.scores_dir)
    table = contrasts(runs)

    print("| Run | n | MRCR | Blank finals | Length stops | Blank at length stop |\n|---|---:|---:|---:|---:|---:|")
    accuracy = {}
    for (arm, mode, length), items in runs.items():
        rows = list(items.values())
        accuracy[f"{arm}-{mode}-{length}"] = mean = float(np.mean([score(x) for x in rows]))
        blank, capped = sum(x["blank"] for x in rows), sum(x["stop_reason"] == "length" for x in rows)
        both = sum(x["blank"] and x["stop_reason"] == "length" for x in rows)
        print(f"| {arm} {mode} {length} | {len(rows)} | {mean:.2%} | {blank} | {capped} | {both} |")
    print("\n| Contrast | Difference (pp) | Nominal 95% interval |\n|---|---:|---:|")
    for name, (mean, low, high) in table.items():
        print(f"| {name.replace(' | ', ', ')} | {100 * mean:+.2f} | [{100 * low:+.2f}, {100 * high:+.2f}] |")
    print("\nThinking on, pooled, contribution to the difference (pp):")
    for a, b in (*(("all3", arm) for arm in PAIR_ARMS), ("p1-p3", "control")):
        print(f"- {a} - {b}: " + "; ".join(f"{k} {100 * v:+.2f}" for k, v in blank_split(runs, a, b).items()))

    if args.check:
        audited = json.loads(args.check.read_text())
        assert {row["name"] for row in audited["contrasts"]} == table.keys()
        for row in audited["contrasts"]:
            assert np.allclose(table[row["name"]], (row["difference"], row["low"], row["high"]), rtol=0, atol=1e-9), row
        for name, value in accuracy.items():
            assert abs(value - audited["runs"][name]["accuracy"]) < 1e-12, name
        print(f"\nCHECK OK: {len(table)} contrasts and {len(accuracy)} run scores match the audited readout.")


if __name__ == "__main__":
    main()
