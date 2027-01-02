# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Contrast complete artifacts and tokens whose values change between branches."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import compare
import numpy as np
from transformers import AutoTokenizer


def spans(value, other, root, start=0):
    if value == other:
        return []
    if not isinstance(value, list) or len(value) != len(other):
        return [(start, start + len(compare.target_text(root, value)))]
    result = []
    cursor = start + 1
    for a, b in zip(value, other, strict=True):
        result.extend(spans(a, b, root, cursor))
        cursor += len(compare.target_text(root, a)) + 1
    return result


def score(model, root):
    name, revision = compare.MODELS[model].split("@")
    tok = AutoTokenizer.from_pretrained(name, revision=revision, local_files_only=True)
    with compare.output_path(root, model).open() as stream:
        records = [json.loads(line) for line in stream]
    by_id = {row["key"]: row for row in records}
    assert len(by_id) == len(records) == sum(1 for _ in compare.sample(root))
    extra = root / f"prefill-{model}.jsonl"
    if extra.exists():
        with extra.open() as stream:
            responses = {r["key"]: r for r in map(json.loads, stream)}
        assert responses.keys() == by_id.keys()
    else:
        responses = by_id
    groups = defaultdict(list)
    for key, _, gold, other in compare.sample(root):
        row = by_id[key]
        assert row["model"] == compare.MODELS[model]
        text = compare.target_text(root, gold)
        offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        changed = spans(gold, other, root)
        mask = [any(a < d and b > c for c, d in changed) for a, b in offsets]
        loss = row["gold"][:-1]
        assert len(mask) == len(loss)
        try:
            pred = json.loads(row["text"])
            valid = True
        except json.JSONDecodeError:
            pred = None
            valid = False
        try:
            assisted = json.loads(responses[key]["text"])
        except json.JSONDecodeError:
            assisted = None
        values = [
            sum(loss),
            len(text.encode()),
            sum(x for x, m in zip(loss, mask, strict=True) if m),
            sum(mask),
            sum(row["gold"]) < sum(row["other"]),
            compare.target_text(root, pred) == text,
            valid,
            row["finish"] == "length",
            compare.target_text(root, assisted) == text,
            sum(row["other"]) - sum(row["gold"]),
            sum(len(text[c:d].encode()) for c, d in changed),
        ]
        groups[key.split("-")[0]].append(values)
        groups["all"].append(values)
        if root.name != "regional" and not key.startswith("withdraw"):
            groups["original"].append(values)
        if not key.startswith("games"):
            groups["nongame"].append(values)
    return {k: np.array(v).reshape(-1, 2, 11) for k, v in groups.items()}


def summarize(data):
    nll, size, change, tokens, win, exact, valid, trunc, prefill, _, changed_size = data.sum(axis=(0, 1))
    return [
        round(nll / size / math.log(2), 4),
        round(change / tokens, 4),
        int(win),
        int(data[:, :, 4].prod(1).sum()),
        int(exact),
        int(data[:, :, 5].prod(1).sum()),
        int(valid),
        int(trunc),
        int(prefill),
        int(data[:, :, 8].prod(1).sum()),
        int((data[:, :, 9].sum(1) > 0).sum()),
        round(change / changed_size / math.log(2), 4),
    ]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    snow, qwen = [score(m, root) for m in ["snow", "qwen"]]
    print("bpb, changed nats, win, both win, exact, both exact, valid, trunc, prefill, both, assignment, changed bpb")
    rng = np.random.default_rng(245)
    for k, a in snow.items():
        b = qwen[k]
        print(k, len(a), json.dumps(summarize(a)), json.dumps(summarize(b)))
        match = (a[:, :, 9].sum(1) > 0).astype(float) - (b[:, :, 9].sum(1) > 0)
        print("assignment delta CI", np.quantile(rng.choice(match, (10000, len(a))).mean(1), [0.025, 0.975]))
        for j in [4, 5]:
            delta = a[:, :, j].prod(1) - b[:, :, j].prod(1)
            ci = np.quantile(rng.choice(delta, (10000, len(a))).mean(1), [0.025, 0.975])
            print(j, np.round(100 * np.array([delta.mean(), *ci]), 1))
