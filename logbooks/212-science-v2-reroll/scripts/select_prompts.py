# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pick 100 looping rows and 20 controls from a seeded sample of the leaf.

Usage: select_prompts.py SAMPLE.jsonl.gz LABELS.jsonl OUT_DIR

SAMPLE rows have sample_idx and text (the rendered chat row). LABELS rows have key (a sample_idx), looping and
verdict, from an earlier blind read of part of the sample.
"""

import gzip
import json
import random
import re
import sys
from pathlib import Path

from recheck_screen import LOOPING_SIGNALS, prose_signals

LOOPING_ROWS = 100
CONTROL_ROWS = 20
MIN_RECHECKS = 25
USER = re.compile(r"<\|start_header_id\|>user<\|end_header_id\|>\n?(.*?)<\|eot_id\|>", re.S)
ASSISTANT = "<|start_header_id|>assistant<|end_header_id|>"
THOUGHT_MARKERS = (("<|start_think|>", "<|end_think|>"), ("<think>", "</think>"))


def split_reasoning(text):
    """Return (thought, final) for the last assistant turn, or None if the row is malformed."""
    body = text.rpartition(ASSISTANT)[2].lstrip()
    for start, end in THOUGHT_MARKERS:
        if body.startswith(start):
            thought, closing, rest = body[len(start) :].partition(end)
            final = rest.partition("<|eot_id|>")[0]
            return (thought, final) if closing and thought.strip() and final.strip() else None
    return None


def main():
    sample = {r["sample_idx"]: r for r in map(json.loads, gzip.open(sys.argv[1], "rt"))}
    labels = {r["key"]: r for r in map(json.loads, Path(sys.argv[2]).open())}
    parts = {k: split for k, row in sample.items() if (split := split_reasoning(row["text"]))}
    signals = {k: prose_signals(thought) for k, (thought, _) in parts.items()}
    looping = {k for k, s in signals.items() if LOOPING_SIGNALS & set(s)}

    read_heavy = [k for k in sorted(looping) if k in labels and labels[k]["looping"] == "heavy"]
    very_dense = [k for k in sorted(looping - set(labels)) if signals[k].get("recheck_density", 0) >= MIN_RECHECKS]
    controls = [
        k
        for k in sorted(set(labels) & set(parts) - looping)
        if labels[k]["looping"] == "none" and labels[k]["verdict"] == "keep"
    ]

    seen = set()

    def take(keys, group, limit):
        picked = []
        for key in keys:
            if len(picked) == limit:
                break
            (prompt,) = USER.findall(sample[key]["text"])
            prompt = prompt.strip()
            if prompt in seen:
                continue
            seen.add(prompt)
            thought, final = parts[key]
            picked.append({"group": group, "sample_idx": key, "prompt": prompt, "thought": thought, "final": final})
        return picked

    chosen = take(read_heavy + very_dense, "looping", LOOPING_ROWS)
    random.Random("reroll-13821").shuffle(chosen)
    chosen += take(controls, "control", CONTROL_ROWS)

    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "originals.jsonl").open("w") as originals, (out / "prompts.jsonl").open("w") as prompts:
        for pair_id, row in enumerate(chosen):
            originals.write(json.dumps({"pair_id": pair_id, **row}, ensure_ascii=False) + "\n")
            prompts.write(json.dumps({"pair_id": pair_id, "prompt": row["prompt"]}, ensure_ascii=False) + "\n")
    print("looping", len(chosen) - CONTROL_ROWS, "controls", CONTROL_ROWS)


if __name__ == "__main__":
    main()
