# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Distinguish productive checks, answer markers and nonadjacent copying on GPQA."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from evalrecords.rollout_results import logical_samples, terminal_attempts
from extract import BOX
from finestore.reader import ReadView
from paired import ARMS, GPQA, load_rows
from review import panel
from scipy.stats import hypergeom
from transformers import AutoTokenizer


def repeated(words: list[str], prompt: list[str], size: int) -> int:
    """Maximum number of disjoint occurrences, ignoring 16-word matches to the prompt."""
    source = {tuple(prompt[i : i + 16]) for i in range(len(prompt) - 15)}
    blocked = [0]
    for i in range(len(words) - 15):
        blocked.append(blocked[-1] + int(tuple(words[i : i + 16]) in source))
    counts = Counter()
    allowed = {}
    for i in range(len(words) - size + 1):
        if blocked[i + size - 15] != blocked[i]:
            continue
        phrase = tuple(words[i : i + size])
        if i >= allowed.get(phrase, 0):
            counts[phrase] += 1
            allowed[phrase] = i + size
    return max(counts.values(), default=0)


def questions(root: Path) -> dict[str, str]:
    reader = ReadView(str(root / ARMS[0] / "results"))
    samples = {(r["trial_id"], r["doc_id"]): r for r in logical_samples(reader)}
    prompts = {}
    for (dataset, source, trial), a in terminal_attempts(reader).items():
        s = samples[f"{dataset}/{trial}/{a['retry']}", a["task_id"]]
        prompts[f"{source}::t{trial}"] = "\n".join(m["content"] for m in s["prompt_messages"])
    return prompts


def annotate(rows: list[dict], root: Path, scratch: Path, tokenizer) -> None:
    prompts = questions(root)
    for r in rows:
        raw = json.loads((scratch / "blind" / (r["blind_id"] + ".json")).read_text())
        t = raw["reason"]
        for k in (32, 64, 128):
            r[f"copies{k}"] = repeated(t.split(), prompts[r["uid"]].split(), k) if r["nonempty"] else None
        first = BOX.search(t)
        r["box_tail"] = (
            len(tokenizer.encode(t[first.end() :] + "\n\n" + raw["final"], add_special_tokens=False)) if first else None
        )
        r["box_switch"] = bool(first and BOX.findall(raw["final"]) and first[1] != BOX.findall(raw["final"])[-1])


def study(rows: list[dict], verdicts: list[dict]) -> None:
    answered = [r for r in rows if r["nonempty"]]
    for field in ("after", "box_tail"):
        durations = [r[field] for r in answered if r[field] is not None]
        print(field, len(durations), "median, p90, total", np.percentile(durations, [50, 90]), sum(durations))
        for k in (256, 1024, 4096, 16384):
            tails = [r for r in answered if (r[field] or 0) >= k]
            print(
                k,
                len(tails),
                "correct",
                sum(r["correct"] for r in tails),
                "changed",
                sum(r["early"].endswith("_changed") if field == "after" else r["box_switch"] for r in tails),
            )
    for k in (32, 64, 128):
        hits = [r for r in answered if r[f"copies{k}"] >= 3]
        print(
            k,
            "words repeated at least 3 times",
            len(hits),
            "correct",
            sum(r["correct"] for r in hits),
            "tokens",
            sum(r["tokens"] for r in hits),
            "max copies",
            max((r[f"copies{k}"] for r in hits), default=0),
        )
    print(
        "tail and unchanged candidate",
        Counter((r["correct"], r["early"]) for r in answered if (r["after"] or 0) >= 1024),
    )
    print("length cap with right early candidate", sum(r["capped"] and r["early"] == "right_changed" for r in rows))
    audit = {x["uid"]: x["final_label"] for x in verdicts}
    print(
        "64-word repeats in completions vs judge",
        Counter(audit.get(r["uid"], "unseen") for r in answered if r["copies64"] >= 3),
    )
    print("exact repeat vs judge", Counter(audit.get(r["uid"], "unseen") for r in rows if r["period"]))
    print("marker agreement", Counter((r["box_switch"], r["correct"]) for r in answered if r["box_tail"] is not None))


def compare(a: list[dict], b: list[dict], verdicts: list[dict]) -> None:
    labels = {(v["arm"], v["uid"]): v["final_label"] for v in verdicts}
    pairs = list(zip(a, b, strict=True))
    assert all(x["uid"] == y["uid"] for x, y in pairs)
    for x, y in ((a, b), (b, a)):
        print(
            x[0]["arm"],
            "judged passes by counterpart outcome",
            Counter(
                (s["correct"], labels[r["arm"], r["uid"]])
                for r, s in zip(x, y, strict=True)
                if r["correct"] and (r["arm"], r["uid"]) in labels
            ),
        )
    for outcome in ((1, 1), (0, 1), (1, 0), (0, 0)):
        subset = [(x, y) for x, y in pairs if (x["correct"], y["correct"]) == outcome]
        for idx in (0, 1):
            part = [p[idx] for p in subset]
            print(
                outcome,
                part[0]["arm"],
                "n",
                len(part),
                "cap",
                sum(r["capped"] for r in part),
                "after >=1024",
                sum(r["nonempty"] and (r["after"] or 0) >= 1024 for r in part),
                "box tail >=1024",
                sum(r["nonempty"] and (r["box_tail"] or 0) >= 1024 for r in part),
                "copies64",
                sum((r["copies64"] or 0) >= 3 for r in part),
            )
    for feature in ("after", "box_tail", "copies64"):
        threshold = 3 if feature == "copies64" else 1024
        print(
            feature,
            "paired among common passes",
            Counter(
                ((x[feature] or 0) >= threshold, (y[feature] or 0) >= threshold)
                for x, y in pairs
                if x["correct"] and y["correct"]
            ),
        )
    print(
        "R9 overlap by transitions and D correctness",
        Counter(
            (labels[x["arm"], x["uid"]], labels[y["arm"], y["uid"]], y["correct"])
            for x, y in pairs
            if (x["arm"], x["uid"]) in labels and (y["arm"], y["uid"]) in labels
        ),
    )
    print("D-only upper limit, flagged passes", max(n for n in range(200) if hypergeom.cdf(2, 199, n, 29) >= 0.05))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("verdicts", type=Path)
    args = parser.parse_args()
    rows = load_rows(args.scratch / "trials.jsonl")
    verdicts = [v for v in load_rows(args.verdicts) if v["benchmark"] == GPQA]
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    annotate(rows, args.snapshots, args.scratch, tokenizer)
    for arm in ARMS:
        print(arm)
        study([r for r in rows if r["arm"] == arm], [v for v in verdicts if v["arm"] == arm])
    compare([r for r in rows if r["arm"] == ARMS[0]], [r for r in rows if r["arm"] == ARMS[2]], verdicts)
    print("review panel", len(panel(rows, verdicts)))
    with (args.scratch / "features.jsonl").open("w") as f:
        for row in rows:
            print(json.dumps(row), file=f)


if __name__ == "__main__":
    main()
