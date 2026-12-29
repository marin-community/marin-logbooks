# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hold out both arms' outcomes on one attempt, and test for early delimiter matches."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from lengths import MX, interval
from paired import ARMS, SEED, load_rows
from transformers import AutoTokenizer


def compare(before: list[dict], after: list[dict], tag: str) -> None:
    assert all(x["uid"] == y["uid"] for x, y in zip(before, after, strict=True))
    n = len(before) // 3
    assert all(len({r["question"] for r in before[i : i + 3]}) == 1 for i in range(0, len(before), 3))
    a, b = (np.array([r["correct"] for r in rows]).reshape(n, 3) for rows in (before, after))
    x, y = (np.array([r["total"] for r in rows]).reshape(n, 3) for rows in (before, after))
    # For an attempt, did the unedited model pass both OTHER attempts?
    keep = a.sum(axis=1, keepdims=True) - a == 2
    draws = np.random.default_rng(SEED).integers(0, n, (20000, n))
    print(tag, "N, questions", keep.sum(), keep.any(axis=1).sum())
    for name, u, v in [
        ("correct", a, b),
        ("limit", *(np.array([r["length"] for r in rows]).reshape(n, 3) for rows in (before, after))),
        ("tokens", x, y),
        ("first 8192", np.minimum(x, 8192), np.minimum(y, 8192)),
    ]:
        s, t = ((metric * keep).sum(axis=1) for metric in (u, v))
        if name in ("tokens", "first 8192"):
            print(
                name,
                s.sum(),
                t.sum(),
                "pct",
                100 * (t.sum() / s.sum() - 1),
                interval(100 * (t[draws].sum(axis=1) / s[draws].sum(axis=1) - 1)),
            )
        else:
            print(
                name,
                s.sum(),
                t.sum(),
                "pp",
                100 * (t.sum() - s.sum()) / keep.sum(),
                interval(100 * (t - s)[draws].sum(axis=1) / keep.sum(axis=1)[draws].sum(axis=1)),
            )


def boundaries(scratch: Path, tok) -> None:
    """Stress-test the old delimiter component set on reconstructed BF16 completions only."""
    marker = tok.encode("</think>", add_special_tokens=False)
    symbols = set(marker)
    for arm in ARMS:
        counts = Counter()
        for r in load_rows(scratch / "features.jsonl"):
            if r["arm"] != arm or not r["nonempty"]:
                continue
            raw = json.loads((scratch / "blind" / (r["blind_id"] + ".json")).read_text())
            text = "<think>\n" + raw["reason"] + "\n</think>\n" + raw["final"]
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            start = text.rindex("</think>")
            k = next(i for i, v in enumerate(enc["input_ids"]) if v in symbols)
            first, last = enc["offset_mapping"][k]
            counts["total"] += 1
            counts["early"] += int(last <= start)
            counts["in marker"] += int(first < start + len("</think>") and last > start)
            counts["native in fallback"] += int(128003 in enc["input_ids"])
            counts["literal sequence at marker"] += int(
                any(
                    offset[0] == start and enc["input_ids"][i : i + len(marker)] == marker
                    for i, offset in enumerate(enc["offset_mapping"])
                )
            )
        print(arm, counts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    lengths = load_rows(args.scratch / "lengths.jsonl")
    for name, ids in (("BF16", ARMS[::2]), ("MXFP8", MX)):
        base, edit = ([r for r in lengths if r["arm"] == a] for a in ids)
        compare(base, edit, name)
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    boundaries(args.scratch, tok)


if __name__ == "__main__":
    main()
