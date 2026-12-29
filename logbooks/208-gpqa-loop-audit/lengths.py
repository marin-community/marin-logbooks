# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Locate changes in GPQA completion lengths in two distinct serving configurations."""

import argparse
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from evalrecords.rollout_results import benchmark_scores, logical_samples, terminal_attempts
from extract import BOX, COMMITMENT
from finestore.commit import read_snapshot
from finestore.layout import FineStoreLayout
from finestore.reader import ReadView
from paired import ARMS, GPQA, SEED, load_rows
from transformers import AutoTokenizer

MX = ("mx0", "mxD")
COMMITS = {
    **dict(
        zip(
            ARMS,
            ("ecd1086ae437407da8b52b703ffe9c33", "22d8f93a3d8b4256804c3ac8c8aa7549", "f4db662225a1418aa9ff3462f2660ecd"),
            strict=True,
        )
    ),
    "mx0": "1a557e93fca34f96bd385ed4f8e939b6",
    "mxD": "1ac270ca09084a109686e549180da626",
}
TOTALS = dict(zip((*ARMS, *MX), (7401492, 5091558, 4892416, 17112841, 12690673), strict=True))
DRAWS = 20000


def measure(root: Path, arm: str, tokenizer, scratch: Path) -> list[dict]:
    location = str(root / arm / "results")
    snapshot = read_snapshot(FineStoreLayout(location))
    assert snapshot.manifest.commit_id == COMMITS[arm]
    reader = ReadView(location, snapshot)
    samples = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}
    trials = terminal_attempts(reader)
    scores = benchmark_scores(reader, include_trials=True)[GPQA].primary_trials
    assert scores and trials.keys() == scores.keys() and len(scores) == len(samples)
    blobs = reader.read_blobs([a["result_blob"] for a in trials.values()])
    rows = []

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    for key, a in sorted(trials.items()):
        dataset, question, trial = key
        s = samples[(f"{dataset}/{trial}/{a['retry']}", a["task_id"])]
        raw = json.loads(blobs[a["result_blob"]])
        (step,) = raw["conversations"][-1]["steps"]
        turn = step["turn"]
        message = turn["metadata"]["evaluation_raw_message"]
        reason = message.get("reasoning") or message.get("reasoning_content") or ""
        final = message.get("content") or ""
        uid = f"{question}::t{trial}"
        masked = hashlib.sha256(f"208/{arm}/{uid}".encode()).hexdigest()[:16]
        if arm in ARMS and final:
            path = scratch / "blind" / (masked + ".json")
            path.write_text(json.dumps(dict(reason=reason, final=final)))
        score = scores[key][0]
        assert score in (0, 1) and score == s["grading"]["score"]
        assert not score or final
        n = a["completion_tokens"]
        assert n is not None
        prompt = hashlib.sha256(json.dumps(s["prompt_messages"], sort_keys=True).encode()).hexdigest()
        box, marker = BOX.search(reason), COMMITMENT.search(reason)
        rows.append(
            dict(
                arm=arm,
                question=question,
                uid=uid,
                prompt=prompt,
                correct=bool(score),
                length=a["stop_reason"] == "length",
                total=n,
                visible=count(final),
                thinking=count(reason) if final else None,
                tail=count(reason[marker.end() :]) if marker and final else None,
                box_tail=count(reason[box.end() :]) if box and final else None,
                native=bool(turn.get("response_token_ids")),
            )
        )
    assert sum(r["total"] for r in rows) == TOTALS[arm]
    assert len(rows) == (594 if arm in MX else 240)
    print(
        arm,
        "n, native ids, correct, length",
        len(rows),
        *(sum(x[k] for x in rows) for k in ("native", "correct", "length")),
        flush=True,
    )
    return rows


def interval(estimates: np.ndarray) -> np.ndarray:
    return np.round(np.percentile(estimates, [2.5, 97.5]), 3)


def summarize(x: np.ndarray, y: np.ndarray, mask: np.ndarray, draws: np.ndarray, desc: str) -> None:
    """Bootstrap the ratio of sums and difference, keeping three trials per question."""
    a, b = x[mask], y[mask]
    diff = b - a
    sx, sy, n = ((m * mask).sum(axis=1) for m in (x, y, np.ones_like(x)))
    bx, by, bn = (m[draws].sum(axis=1) for m in (sx, sy, n))
    assert np.all(bn > 0) and np.all(bx > 0)
    print(desc, "n, questions, tokens, delta", len(diff), (n > 0).sum(), a.sum(), b.sum(), diff.sum())
    print(
        "mean delta",
        diff.mean(),
        interval((by - bx) / bn),
        "pct",
        100 * diff.sum() / a.sum(),
        interval(100 * (by - bx) / bx),
    )
    print(
        "positive, zero, negative",
        (diff > 0).sum(),
        (diff == 0).sum(),
        (diff < 0).sum(),
        "pct positive CI",
        interval(100 * ((y > x) & mask).sum(axis=1)[draws].sum(axis=1) / bn),
    )
    print(
        "p50,90,95,99,max before/after, delta",
        np.percentile([a, b, diff], [50, 90, 95, 99, 100], axis=1).round(1).T.tolist(),
    )
    cross = sy - sx
    print("change by question", (cross > 0).sum(), (cross < 0).sum(), "extremes", cross.min(), cross.max())
    leave = 100 * (diff.sum() - cross) / (a.sum() - sx)
    print("leave-one-question-out range", leave.min(), leave.max())


def reassign(x: np.ndarray, y: np.ndarray, a: np.ndarray, b: np.ndarray) -> None:
    """Find extreme common pass deltas, re-pairing three draws independently in each question."""
    perm = list(itertools.permutations(range(3)))
    mask = a[:, None, :] & b[:, perm]
    diffs = ((y[:, perm] - x[:, None, :]) * mask).sum(axis=-1)
    print("min/max total common pass delta", diffs.min(axis=1).sum(), diffs.max(axis=1).sum())
    print("min/max count", mask.sum(axis=2).min(axis=1).sum(), mask.sum(axis=2).max(axis=1).sum())


def compare(name: str, before: list[dict], after: list[dict]) -> None:
    pairs = list(zip(before, after, strict=True))
    assert all(x["uid"] == y["uid"] and x["prompt"] == y["prompt"] for x, y in pairs)
    assert all(len({x["question"] for x in before[i : i + 3]}) == 1 for i in range(0, len(before), 3))
    size = len(before) // 3
    draws = np.random.default_rng(SEED).integers(0, size, (DRAWS, size))
    a, b = (np.array([r["correct"] for r in rows]).reshape(-1, 3) for rows in (before, after))
    x, y = (np.array([r["total"] for r in rows]).reshape(-1, 3) for rows in (before, after))
    print(
        "\n",
        name,
        "all score and token totals",
        a.sum(),
        b.sum(),
        x.sum(),
        y.sum(),
        "tokens per pass",
        x.sum() / a.sum(),
        y.sum() / b.sum(),
    )
    common = a & b
    summarize(x, y, common, draws, "common passes")
    reassign(x, y, a, b)
    fixed = np.broadcast_to(common.all(axis=1, keepdims=True), common.shape)
    summarize(x, y, fixed, draws, "both 3 of 3")
    print("indices", [(int(c.sum()), int((v[c] - u[c]).sum())) for u, v, c in zip(x.T, y.T, common.T, strict=True)])
    print("common delta at accounting ceilings")
    for ceiling in (2048, 4096, 8192, 16384, 32768, 65536):
        print(
            ceiling,
            (np.minimum(y[common], ceiling) - np.minimum(x[common], ceiling)).sum(),
            "all successes by budget",
            (a & (x <= ceiling)).sum(),
            (b & (y <= ceiling)).sum(),
        )
    selected = [(r, s) for r, s in pairs if r["correct"] and s["correct"]]
    for field in ("visible", "thinking", "tail", "box_tail"):
        valid = [(r, s) for r, s in selected if r[field] is not None and s[field] is not None]
        sums = [sum(p[i][field] for p in valid) for i in (0, 1)]
        print(
            field,
            len(valid),
            sums,
            "delta",
            sums[1] - sums[0],
            "total same rows",
            sum(s["total"] - r["total"] for r, s in valid),
        )
    print(
        "max abs residual outside reasoning/final per pass",
        max(abs(r["total"] - r["thinking"] - r["visible"]) for p in selected for r in p),
    )
    print("top 5 common pair increases/decreases", sorted((y - x)[common])[-5:], sorted((y - x)[common])[:5])
    for group in (common, ~a & b, a & ~b, ~a & ~b):
        print("both, new, lost, neither", group.sum(), x[group].sum(), y[group].sum())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    print(
        "native and literal",
        tok.encode("<|end_think|>", add_special_tokens=False),
        tok.encode("</think>", add_special_tokens=False),
    )
    (args.scratch / "blind").mkdir(mode=0o700, exist_ok=True)
    arms = {arm: measure(args.snapshots, arm, tok, args.scratch) for arm in COMMITS}
    old = {(r["arm"], r["uid"]): r for r in load_rows(args.scratch / "features.jsonl")}
    for arm in ARMS:
        for r in arms[arm]:
            v = old[arm, r["uid"]]
            assert (r["total"], r["correct"], r["prompt"]) == (v["tokens"], v["correct"], v["prompt"])
    with (args.scratch / "lengths.jsonl").open("w") as f:
        for rows in arms.values():
            for r in rows:
                print(json.dumps(r), file=f)
    orig, c, d = ARMS
    compare("BF16 D over 0", arms[orig], arms[d])
    compare("BF16 C over 0", arms[orig], arms[c])
    compare("BF16 D over C", arms[c], arms[d])
    common = [p for p in zip(*(arms[arm] for arm in ARMS), strict=True) if all(r["correct"] for r in p)]
    print(
        "three-arm matched core",
        len(common),
        [(sum(r["total"] for r in rows), np.median([r["total"] for r in rows])) for rows in zip(*common, strict=True)],
    )
    base, edit = (arms[m] for m in MX)
    compare("MXFP8 D over 0", base, edit)
    seen = {r["question"] for r in arms[orig]}
    old_prompts = {r["uid"]: r["prompt"] for r in arms[orig]}
    print(
        "prompt equality at overlapping IDs",
        Counter(r["prompt"] == old_prompts[r["uid"]] for r in base if r["question"] in seen),
    )
    for split in (True, False):
        sub = [[r for r in rows if (r["question"] in seen) == split] for rows in (base, edit)]
        compare("MXFP8 overlap" if split else "MXFP8 additional", *sub)


if __name__ == "__main__":
    main()
