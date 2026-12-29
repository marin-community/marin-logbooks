# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pair the sealed four-family runs and bootstrap by question within benchmark."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from evalrecords.rollout_results import logical_samples, terminal_attempts
from finestore.reader import ReadView
from paired import ARMS, GPQA, SEED, load_rows
from score_loops import score_one_run
from transformers import AutoTokenizer

BENCHMARKS = ("genomeqa", "arc-agi-2", "ifbench", GPQA)
REPEATS = (1, 2, 1, 3)
MEASURES = ("correct", "capped", "runaway", "tokens")


def extract(path: Path, bench: str, tokenizer: Path) -> list[dict]:
    """Use the original scorer with a relocated sealed results store and no run record."""
    reader = ReadView(str(path / "results"))
    samples = {(s["trial_id"], s["doc_id"]): s for s in logical_samples(reader)}
    prompts = {}
    for (dataset, source, trial), row in terminal_attempts(reader).items():
        sample = samples[(f"{dataset}/{trial}/{row['retry']}", row["task_id"])]
        payload = json.dumps(sample["prompt_messages"] or sample["prompt_text"], sort_keys=True)
        prompts[f"{source}::t{trial}"] = hashlib.sha256(payload.encode()).hexdigest()
    tok = AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
    results = score_one_run(str(path), bench, tok, allow_incomplete=True)["trials"]
    assert len(prompts) == len(results) == len(samples)
    return [
        dict(
            uid=r["key"],
            question=r["key"].rsplit("::t", 1)[0],
            prompt=prompts[r["key"]],
            tokens=r["resp_len"],
            correct=r["score"] >= 0.5,
            capped=r["length_stop"],
            runaway=r["strict"] and (r["length_stop"] or r["cheap_strict_115"]),
        )
        for r in results
    ]


def compare(by_key: dict, a: str, b: str, glm: dict) -> None:
    print(a, "->", b)
    rng = np.random.default_rng(SEED)
    samples = []
    observed = []
    pairs = []
    matched = Counter()
    for bench, reps in zip(BENCHMARKS, REPEATS, strict=True):
        x, y = by_key[bench, a], by_key[bench, b]
        assert len(x) == len(y) == 80 * reps
        diffs = []
        for lrow, rrow in zip(x, y, strict=True):
            assert (lrow["uid"], lrow["prompt"]) == (rrow["uid"], rrow["prompt"])
            diffs.append([int(rrow[name]) - int(lrow[name]) for name in MEASURES])
            first = glm.get((a, bench, lrow["uid"]))
            second = glm.get((b, bench, rrow["uid"]))
            if first and second and "error" not in (first, second):
                matched[first, second] += 1
            pairs.append((lrow, rrow))
        assert all(len({r["question"] for r in x[i : i + reps]}) == 1 for i in range(0, len(x), reps))
        assert len({r["question"] for r in x}) == 80
        question_delta = np.array(diffs).reshape(80, reps, len(MEASURES)).mean(axis=1)
        draws = rng.integers(0, 80, (20000, 80))
        s = question_delta[draws].mean(axis=1)
        avg = question_delta.mean(axis=0)
        samples.append(s)
        observed.append(avg)
        print(bench, avg, np.percentile(s, [2.5, 97.5], axis=0))
    for weights in ((1, 1, 1, 1), REPEATS):
        delta = np.average(observed, axis=0, weights=weights)
        boot = np.average(samples, axis=0, weights=weights)
        print("weights", weights, MEASURES, delta, np.percentile(boot, [2.5, 97.5], axis=0))
    print("GLM both valid", sum(matched.values()), matched)
    print("runaway to pass", Counter((x["runaway"], y["runaway"], y["correct"]) for x, y in pairs))
    for left in (False, True):
        for right in (False, True):
            part = [(x, y) for x, y in pairs if x["correct"] == left and y["correct"] == right]
            print(
                "pass, n, token sums, runaways",
                left,
                right,
                len(part),
                [(sum(r[i]["tokens"] for r in part), sum(r[i]["runaway"] for r in part)) for i in (0, 1)],
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("snapshots", "tokenizer", "gpqa", "audit", "verdicts"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.audit.read_text())["per_arm_summary"]
    glm = {(r["arm"], r["benchmark"], r["uid"]): r["final_label"] for r in load_rows(args.verdicts)}
    rows = load_rows(args.gpqa)
    assert all(r["capped"] for r in rows if r["period"])
    by_key = {(GPQA, a): [dict(r, runaway=bool(r["period"])) for r in rows if r["arm"] == a] for a in ARMS}
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = {
            (bench, a): pool.submit(extract, args.snapshots / bench / a, bench, args.tokenizer)
            for bench in BENCHMARKS[:-1]
            for a in ARMS
        }
        for key, fut in futures.items():
            by_key[key] = fut.result()
    for (bench, a), data in by_key.items():
        target = ref[a]["per_benchmark"][bench]
        for column, name in zip(
            MEASURES, ("pass_count", "length_stop_count", "runaway_strict_count", "total_tokens"), strict=True
        ):
            actual = sum(x[column] for x in data)
            assert actual == target[name], (bench, a, column, actual, target[name])
    print("validated", sum(len(rows) for rows in by_key.values()))
    for i, j in ((0, 2), (1, 2), (0, 1)):
        compare(by_key, ARMS[i], ARMS[j], glm)


if __name__ == "__main__":
    main()
