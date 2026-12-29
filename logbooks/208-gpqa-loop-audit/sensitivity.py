# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check allocation, mechanical exposure to repeats and the reasoning boundary."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from paired import ARMS
from rechecks import questions
from revisits import passages
from scipy.stats import hypergeom
from transformers import AutoTokenizer
from verdicts import joined, panel, weighted

REVIEW = "LLULLLLLUPUULLPLLUPLLLLLULLLLLULULL"


def allocation(rows: list[dict]) -> None:
    """Enumerate independent sample counts on the fixed full Qwen labels."""
    probs, estimates, observed = [], [], []
    for arm in ARMS[::2]:
        values = [r for r in rows if r["arm"] == arm]
        failed = [r for r in values if not r["correct"]]
        passed = [r for r in values if r["correct"]]
        assert all(r["qw"] for r in failed if r["capped"])
        assert all(r["shared"] for r in failed if not r["capped"])
        m = sum(r["shared"] for r in passed)
        k = sum(r["qw"] for r in passed)
        j = np.arange(m + 1)
        probs.append(hypergeom.pmf(j, len(passed), k, m))
        estimates.append((sum(r["qw"] for r in failed) + len(passed) * j / m) * 100 / len(values))
        observed.append(weighted(values, "qw"))
    mass = np.outer(*probs)
    assert np.isclose(mass.sum(), 1)
    diff = estimates[1][None, :] - estimates[0][:, None]
    print(
        "fixed Qwen, mean D - 0, chance of >0, chance >= actual",
        np.sum(diff * mass),
        mass[diff > 0].sum(),
        mass[diff >= observed[1] - observed[0] - 1e-8].sum(),
    )


def exposure(rows: list[dict], root: Path, snapshots: Path) -> None:
    prompt = questions(snapshots)
    a, b = ([r for r in rows if r["arm"] == arm] for arm in ARMS[::2])
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if x["correct"] and y["correct"]]
    assert all(x["uid"] == y["uid"] for x, y in pairs)
    counts = []
    for left, right in pairs:
        texts = [json.loads((root / "blind" / (r["blind_id"] + ".json")).read_text())["reason"] for r in (left, right)]
        size = min(len(t.split()) for t in texts)
        prefixes = [" ".join(t.split()[:size]) for t in texts]
        counts.append([passages(t, prompt[left["uid"]])[0] for t in texts + prefixes])
    for floor in (8, 12, 16, 24):
        hits = np.array(counts) >= floor
        for name, (i, j) in (("all", (0, 1)), ("equal words", (2, 3))):
            print(
                floor, name, Counter(zip(hits[:, i].astype(int).tolist(), hits[:, j].astype(int).tolist(), strict=True))
            )
    # Label the earlier review only after preparing the masked panel.
    for idx, (r, mark) in enumerate(zip(panel(rows), REVIEW, strict=True), 1):
        if r["dispute"] and r["correct"]:
            old = next(x for x in a if x["uid"] == r["uid"])
            print(idx, "disputed pass", r["arm"][3], mark, "original pass", old["correct"], "cap", old["capped"])


def native_check(tokenizer: Path) -> None:
    tok = AutoTokenizer.from_pretrained(str(tokenizer), local_files_only=True)
    close = tok.convert_tokens_to_ids("<|end_think|>")
    assert close == 128003
    for label, answer in (
        ("ordinary", dict(role="assistant", reasoning_content="sample reasoning", content="answer")),
        ("literal", dict(role="assistant", content="<think>sample reasoning\n</think>\n\n")),
        ("native", dict(role="assistant", content="<|start_think|>sample reasoning<|end_think|>")),
    ):
        rendered = tok.apply_chat_template(
            [dict(role="user", content="sample"), answer],
            tokenize=False,
            enable_thinking=True,
            add_generation_prompt=False,
            continue_final_message=label != "ordinary",
        )
        ids = tok.encode(rendered, add_special_tokens=False)
        print(label, "native close count", ids.count(close), "last ids", ids[-7:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scratch", type=Path)
    parser.add_argument("snapshots", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("verdicts", type=Path)
    args = parser.parse_args()
    rows = joined(args.scratch, args.verdicts)
    allocation(rows)
    exposure(rows, args.scratch, args.snapshots)
    native_check(args.tokenizer)


if __name__ == "__main__":
    main()
