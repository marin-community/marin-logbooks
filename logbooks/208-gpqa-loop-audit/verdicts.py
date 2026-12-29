# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare loop labels on the same GPQA outputs. Keep --show output in private scratch."""

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from paired import ARMS, GPQA, SEED, STRATA, load_rows, stratum

FLAGS = {"strict_loop", "rambling_loop"}


def joined(scratch: Path, verdicts: Path) -> list[dict]:
    glm = {(r["arm"], r["uid"]): r for r in load_rows(verdicts) if r["benchmark"] == GPQA}
    qwen = {r["blind_id"]: r for r in load_rows(scratch / "evidence.jsonl")}
    rows = load_rows(scratch / "features.jsonl")
    assert len(glm) == 210 and len(qwen) == len(rows) == 720
    for r in rows:
        q = qwen[r["blind_id"]]
        g = glm.get((r["arm"], r["uid"]))
        if g:
            assert g["approx_tokens"] == r["tokens"] and g["stratum"] == stratum(r)
        r["shared"] = bool(g and g["final_label"] != "error")
        r["g"] = g["final_label"] if r["shared"] else None
        r["q"] = "no_loop" if q["label"] == "productive_check" else q["label"]
        r["elided"] = q["short"]
        r["gl"] = r["g"] in FLAGS
        r["qw"] = r["q"] in FLAGS
        r["dispute"] = r["shared"] and r["gl"] != r["qw"]
        r["both"] = r["gl"] and r["qw"]
        r["either"] = r["gl"] or r["qw"]
        r["repeat"] = bool(r["period"])
        r["pass1"] = g["r9_flagged"] if g else None
    assert sum(r["shared"] for r in rows) == 209
    return rows


def panel(rows: list[dict]) -> list[dict]:
    """Mix disagreements with six controls for each binary agreement, matched on length."""
    rng = random.Random(SEED + 1)
    disputes = [r for r in rows if r["dispute"]]
    audit = disputes.copy()
    for status in (True, False):
        pool = [r for r in rows if r["shared"] and r["nonempty"] and r["gl"] == r["qw"] == status]
        for d in rng.sample(disputes, 6):
            nearest = min(pool, key=lambda r: abs(math.log(r["tokens"] / d["tokens"])))
            audit.append(nearest)
            pool.remove(nearest)
    rng.shuffle(audit)
    return audit


def windows(reason: str, width: int) -> str:
    """Inspect beginning, end, interior and similar distant text. Similarity only selects excerpts."""
    t = re.sub(r"\s+", " ", reason).strip()
    step = max(1, width // 2)
    chunks = [t[i : i + width] for i in range(0, len(t), step)]
    if len(t) < 7 * width:
        return t
    wordsets = [set(re.findall(r"\w{3,}", chunk.lower())) for chunk in chunks]
    pairs = (
        (len(a & b) / max(1, len(a | b)), i, j)
        for i, a in enumerate(wordsets)
        for j, b in enumerate(wordsets[: max(0, i - 3)])
    )
    _, i, j = max(pairs)
    where = {0, (len(chunks) - 2) // 3, 2 * (len(chunks) - 2) // 3, len(chunks) - 2, i, j}
    return "\n".join(f"{k * step / len(t):.0%} {chunks[k]}" for k in sorted(where))


def weighted(rows: list[dict], flag: str) -> float:
    """Same valid denominators and population weights for every labeling of the GLM sample."""
    total = 0.0
    for s in STRATA:
        group = [r for r in rows if stratum(r) == s]
        total += len(group) * np.mean([r[flag] for r in group if r["shared"]])
    return 100 * total / len(rows)


def report(rows: list[dict], published: dict) -> None:
    shared = [r for r in rows if r["shared"]]
    disputed = [r for r in shared if r["dispute"]]
    print("different binary calls", len(disputed), "distinct questions", len({r["question"] for r in disputed}))
    print("subtypes", Counter((r["g"], r["q"]) for r in shared))
    for name, values in (("all", shared), ("disputed", disputed)):
        print(name, "pass1 vs final", Counter((r["pass1"], r["gl"]) for r in values))
        print("elided by Qwen, capped", Counter((r["elided"], r["capped"]) for r in values))
        print("32-word copies >=3", sum((r["copies32"] or 0) >= 3 for r in values))
        print("after >=1024", sum((r["after"] or 0) >= 1024 for r in values))
    for s in STRATA:
        group = [r for r in shared if stratum(r) == s]
        print(s, "GLM/Qwen", Counter((r["gl"], r["qw"]) for r in group))
        print("subtype only", sum(r["both"] and r["g"] != r["q"] for r in group))
    print("shared exact", Counter((r["g"], r["q"]) for r in shared if r["repeat"]))
    for low, high in ((0, 2048), (2048, 8192), (8192, 131073)):
        group = [r for r in shared if r["nonempty"] and low <= r["tokens"] < high]
        print(low, high, "finished, disputed", len(group), sum(r["dispute"] for r in group))
    for arm in ARMS:
        a = [r for r in rows if r["arm"] == arm]
        b = [r for r in a if r["shared"]]
        print(arm, "disputed by group, GLM only?", Counter((stratum(r), r["gl"]) for r in b if r["dispute"]))
        print("both flags by group", Counter(stratum(r) for r in b if r["both"]))
        print("full qwen", Counter((stratum(r), r["qw"]) for r in a))
        other = [v for k, v in published["arms"][arm]["per_benchmark"].items() if k != GPQA]
        for field in ("gl", "qw", "both", "either", "review"):
            if field not in b[0]:
                continue
            rate = weighted(a, field)
            macro = (rate + sum(100 * v["any_loop_rate"] for v in other)) / 4
            pooled = (240 * rate + sum(100 * v["n_pop"] * v["any_loop_rate"] for v in other)) / 560
            print(field, "GPQA, macro, pooled", rate, macro, pooled)
        for key in ("gl", "qw"):
            print(key, "flagged passes", sum(r[key] and r["correct"] for r in b))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("verdicts", type=Path)
    parser.add_argument("published", type=Path)
    parser.add_argument("--show", type=int, nargs="+")
    parser.add_argument("--width", type=int, default=270)
    parser.add_argument("--review", help="One character per masked case, P progress, L cycle, U uncertain")
    args = parser.parse_args()
    rows = joined(args.scratch, args.verdicts)
    audit = panel(rows)
    if args.show:
        for i in args.show:
            answer = json.loads((args.scratch / "blind" / (audit[i - 1]["blind_id"] + ".json")).read_text())
            print("CASE", i, windows(answer["reason"], args.width))
        return
    if args.review:
        assert set(args.review) <= set("PLU")
        for r in rows:
            r["review"] = r["gl"]
        for r, mark in zip(audit, args.review, strict=True):
            if r["dispute"] and mark != "U":
                r["review"] = mark == "L"
        print("GLM/Qwen/review", Counter((r["gl"], r["qw"], m) for r, m in zip(audit, args.review, strict=True)))
        for i, (r, m) in enumerate(zip(audit, args.review, strict=True), 1):
            print(i, r["arm"][3], stratum(r), r["g"], r["q"], m, r["tokens"], r["elided"])
    report(rows, json.loads(args.published.read_text()))


if __name__ == "__main__":
    main()
