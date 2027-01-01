# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Rebuild #67 target masks while retaining every other part of the prompt."""

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

from taskcompendium.importers.tatsu_lab.hinted import mask_words

SHA = "17dd57e403db2b7f68162c7295d1ccf490e2bd1c3fe5fad262f98d88ea1f9afb"
EXCLUDED = {2255, 2276, 2341}
STEPS = {512: 5384, 768: 15642, 1024: 41848, 1536: 124326, 2048: 302416}
VERSION = "mask8-20270101"
END = "\n\nSolution:"


def matrix(raw: bytes) -> dict:
    """Check that the archived masks are exactly reproducible before replacing them."""
    assert hashlib.sha256(raw).hexdigest() == SHA
    rows = {
        (int(r["problem_id"]), round(10 * r["hint"])): r
        for r in json.loads(gzip.decompress(raw))
        if r["method"] == "masking" and int(r["problem_id"]) not in EXCLUDED
    }
    assert len(rows) == 6550
    for (problem, level), r in rows.items():
        ref = solution(rows[problem, 10])
        assert solution(r) == mask_words(ref, level / 10, seed=f"{problem}|0")
        assert r["n"] == 16 and r["max_tokens"] == 1024 and r["top_k"] == 1000
    return rows


def solution(row: dict) -> str:
    assert row["prompt"].endswith(END)
    return row["prompt"].rsplit("Hint: ", 1)[1].removesuffix(END)


def redact(row: dict) -> str:
    """Replace standalone gold strings, retaining one word slot per matched word."""
    text = solution(row)
    gold = row["grading"]["document"]["solution"]
    answer = gold.removeprefix(r"$\boxed{").removesuffix("}$")
    assert answer and gold == r"$\boxed{" + answer + "}$"
    changed = re.sub(r"(?<![\d.])" + re.escape(answer) + r"(?![\d.])", lambda m: re.sub(r"\S+", "<mask>", m[0]), text)
    assert len(changed.split()) == len(text.split())
    return changed


def requests(rows: dict, rep: int, arm: str) -> list[dict]:
    """Each run handles one mask over H=.1 to .9, or the redacted full solution at rep 8."""
    assert arm in ("main", "redact") and 0 <= rep < 8 + (arm == "redact")
    output = []
    for (pid, h), r in rows.items():
        if (h == 10) != (rep == 8):
            continue
        full = rows[pid, 10]
        seed = f"{pid}|{VERSION}|{rep}"
        original = mask_words(solution(full), h / 10, seed=seed)
        shown = original
        if arm == "redact":
            shown = mask_words(redact(full), h / 10, seed=seed)
            if shown == original:
                continue
        prefix = r["prompt"].rsplit("Hint: ", 1)[0]
        output.append(dict(r, prompt=prefix + "Hint: " + shown + END, n=16 if h == 10 else 2))
    return output


if __name__ == "__main__":
    source = matrix(Path(sys.argv[1]).read_bytes())
    for arm in ["main", "redact"]:
        for i in range(8 + (arm == "redact")):
            batch = requests(source, i, arm)
            print(arm, i, len(batch), sum(r["n"] for r in batch))
