# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic token losses, panels and a probability-space mixture oracle."""

import gzip
import hashlib
import json
import math
from dataclasses import asdict

import numpy as np

from .conditional_bias import _conditional_record
from .conditional_report import ARMS
from .corpus import TOKENIZER_REVISION, Example
from .long_agents import write_panel
from .measure import Trial, _record
from .prefix_swap import _hash
from .residual_report import CAPS, GUARD, SMOOTHING, STRENGTHS

SHIFT = {"4k": 0.03, "16k": 0.02, "32k": 0.01, "full": -0.01}
NATIVE = {"4k": [3, 2, 4], "16k": [4, 2, 1], "32k": [2, 1, 5], "full": [1, 3, 2]}
CORRECTED = {"4k": [2, 2, 4], "16k": [3, 2, 1], "32k": [1, 1, 5], "full": [2, 1, 1]}


def conditional_row(ex, cap, *, token_losses=True):
    trial = Trial(ex, cap, [1, 2, 3], [4, 5, 6])
    # A large fourth value tests that right padding enters neither totals nor the mixture.
    native = np.array([*NATIVE[cap], 90.0])
    changes = np.zeros((4, len(ARMS)))
    changes[:3, tuple(ARMS).index("primary")] = CORRECTED[cap] - native[:3]
    # The other arm saves 0.01 BPB on every document in both views.
    changes[0, tuple(ARMS).index("blend_0125")] = -0.01 * len(ex.target.encode())
    changes[3] = 99
    return _conditional_record(trial, -native * math.log(2), changes, guard=0, temperature=32, token_losses=token_losses)


def mixture_bits(short, longer):
    # Direct probability-space oracle. The full-view prior odds are two to one.
    total = evidence = 0.0
    for a, b in zip(short, longer, strict=True):
        odds = 2 ** (1 + evidence)
        total -= math.log2((2**-a + odds * 2**-b) / (1 + odds))
        evidence = 0.9375 * evidence + 0.25 * (a - b)
    return total


def conditional_panel(root, *sources, stage="ctx65k"):
    shifts = {**SHIFT, "64k": 0.05, "128k": -0.02} if stage == "ctx262k" else SHIFT
    prompts = {cap: cap for cap in shifts}
    examples = [
        Example("book", "a", prompts, "cat"),
        Example("book", "b", prompts, "échoes"),
        Example("code", "a", prompts, "x" * 20),
        Example("agent", "a", prompts, "y" * 8),
    ]
    examples = [ex for ex in examples if ex.source in sources]
    prefix = "-".join(sources)
    corpus = root / f"{prefix}.gz"
    digest = write_panel(corpus, examples)

    def scores(recipe):
        rows = []
        for ex in examples:
            for cap in prompts:
                # Reuse the fixture's token distributions at the new caps, with distinct prompts.
                row = conditional_row(ex, {"64k": "32k", "128k": "16k"}.get(cap, cap))
                row["conditional"]["temperature"] = 16
                row.update(
                    condition=cap,
                    prompt_hash=hashlib.sha256(prompts[cap].encode()).hexdigest(),
                    checkpoint=recipe,
                    dataset_hash=digest,
                    stage=stage,
                    size="d2048",
                    tokenizer_revision=TOKENIZER_REVISION,
                )
                if recipe == "joint":
                    change = row["n_bytes"] * shifts[cap]
                    row["token_bits"][0] += change
                    row["bits"] += change
                    row["first_bits"] += change
                rows.append(json.dumps(row) + "\n")
        path = root / f"{prefix}-{recipe}.jsonl"
        path.write_text("".join(rows if recipe == "standard" else reversed(rows)))
        return path

    return corpus, scores("standard"), scores("joint")


def ordinary_panel(tmp_path, documents):
    examples = []
    for source, uid, target, scores in documents:
        examples.append(Example(source, uid, {c: f"history {c}" for c in scores}, target))
    path, corpus = tmp_path / "bits.jsonl", tmp_path / "data.gz"
    digest = write_panel(corpus, examples)
    with path.open("w") as output:
        for ex, (_, _, _, scores) in zip(examples, documents, strict=True):
            for cap, values in scores.items():
                row = dict(
                    source=ex.source,
                    uid=ex.uid,
                    condition=cap,
                    bits=float(np.sum(values)),
                    token_bits=list(values),
                    n_tokens=len(values),
                    n_bytes=len(ex.target.encode()),
                    dataset_hash=digest,
                    prompt_hash=_hash(ex.prompts[cap]),
                    target_hash=_hash(ex.target),
                    distance=None,
                    needles=None,
                    greedy_exact=None,
                )
                output.write(json.dumps(row) + "\n")
    return path, corpus


def residual_panel(tmp_path):
    corpus, path = tmp_path / "examples.gz", tmp_path / "scores"
    prompts = {cap: cap for cap in (*CAPS, "full")}
    examples = [
        Example("book", "a", prompts, "x"),
        Example("book", "b", prompts, "yé"),
        Example("code", "a", prompts, "a" * 30),
        Example("code", "b", prompts, "b" * 20),
    ]
    data = "".join(json.dumps(asdict(ex)) + "\n" for ex in examples).encode()
    corpus.write_bytes(gzip.compress(data))
    rows = []
    for ex in examples:
        for cap in prompts:
            active = cap in ("32k", "full")
            trial = Trial(ex, cap, [3] * (GUARD + 2 if active else 4), [5])
            n = len(ex.target.encode())
            row = _record(trial, np.array([-n * np.log(2)]), None, False)
            # The book has unequal byte denominators. The correction saves one bit per document.
            # The foreign correction costs an extra 0.3 bits per byte on every full document.
            own = -1 if ex.source == "book" else -n / 10
            factor = {"4k": 0, "16k": 0, "32k": 0.5, "full": 1.0}[cap]
            slopes = factor * np.array([own, own + 0.3 * n])
            row.update(
                dataset_hash=hashlib.sha256(data).hexdigest(),
                checkpoint="native",
                residual=dict(
                    guard=GUARD,
                    smoothing=SMOOTHING,
                    strengths=STRENGTHS,
                    bank=int(active),
                    donor={"a": "b", "b": "a"}[ex.uid] if active else None,
                    slope_bits=slopes.tolist(),
                    delta_bits=np.outer(slopes, STRENGTHS).tolist(),
                ),
            )
            rows.append(row)
    path.write_text("".join(json.dumps(row) + "\n" for row in reversed(rows)))
    return path, corpus
