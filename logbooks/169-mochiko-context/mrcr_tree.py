# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""All-ordinal MRCR cross-entropy and greedy accuracy within a fixed answer set.

Run from a checkout containing the existing choice and ordinal-switch scores:

    uv run python -m logbooks.169-mochiko-context.mrcr_tree \
      --corpus /tmp/m169-choice16.jsonl.gz --swaps /tmp/m169-reverse16.jsonl.gz \
      --pair scratch/scores/cg169-c16-d1536-16-a.jsonl scratch/scores/cg169-r16-d1536-16-a.jsonl \
      --pair scratch/scores/cg169-c16-q2b-a.jsonl scratch/scores/cg169-r16-q2b-a.jsonl

At each branch in the answer prefix tree, normalize over its distinct next tokens.
Single-child steps cost zero. Sum branch losses along the requested path. Greedy
success requires winning every branch, splitting ties uniformly. These are
teacher-forced scores with a supplied nonce and constrained answer vocabulary.

Uniform answers cost log2(n) bits. Uniform children cost the sum of log2(branch
width) along each path, averaged over answers. The latter depends on tokenization.
Average all requested ordinals per conversation, then weight conversations equally.
Gains are short minus full CE and full minus short accuracy. Deltas compare to
the first model. Only the original request in each group is an official MRCR row.
"""

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .analysis import RESAMPLES, SEED, _estimate
from .mrcr_choice import CONDITIONS, NEEDLES, Choice, SummaryRow, read_panel
from .mrcr_swap import _scores, swaps


def _conversation(group: list[Choice], scores: dict, condition: str) -> np.ndarray:
    """Recover the tree from pairwise prefix lengths under every requested ordinal."""
    rows = [scores[ex.uid, condition] for ex in group]
    if len({row["prompt_tokens"] for row in rows}) != 1:
        raise ValueError(f"Ordinal edits changed prediction positions for {group[0].uid}")
    index = {ex.target: i for i, ex in enumerate(group)}
    n = len(group)
    prefix = np.full((n, n), np.iinfo(np.int64).max)
    for i, (ex, row) in enumerate(zip(group, rows, strict=True)):
        if any(type(k) is not int or k < 0 for k in row["prefix_tokens"]):
            raise ValueError(f"Invalid prefix length for {ex.uid}")
        prefix[i, [index[foil] for foil in ex.foils]] = row["prefix_tokens"]
    # If A and B share k tokens with C, they must share at least k with each other.
    if not np.array_equal(prefix, prefix.T) or np.any(
        prefix[:, :, None] < np.minimum(prefix[:, None, :], prefix[None, :, :])
    ):
        raise ValueError(f"Inconsistent answer prefixes for {group[0].uid}")

    paths = []
    for i, (ex, row) in enumerate(zip(group, rows, strict=True)):
        nodes = defaultdict(dict)
        for foil, (gold, other) in zip(ex.foils, row["logp_pairs"], strict=True):
            j = index[foil]
            depth = prefix[i, j]
            # Foils B and C diverging from A at k share a child iff prefix(B,C) > k.
            # Identify a child by its first leaf. The diagonal includes B itself.
            child = np.flatnonzero(prefix[j] > depth)[0]
            node = nodes[depth]
            if node.setdefault(i, gold) != gold or node.setdefault(child, other) != other:
                raise ValueError(f"Repeated next token has different scores for {ex.uid}")
        loss, greedy, uniform = 0.0, 1.0, 0.0
        for node in nodes.values():
            relative = np.array(list(node.values())) - node[i]
            loss += np.logaddexp.reduce(relative) / math.log(2)
            greedy *= 0.0 if relative.max() > 0 else 1 / np.count_nonzero(relative == 0)
            uniform += math.log2(len(node))
        paths.append((loss, greedy, uniform))
    return np.mean(paths, axis=0)


def summarize(corpus: str, alternate: str, pairs: Sequence[tuple[Path, Path]]) -> list[dict]:
    """Bootstrap whole conversations within needle counts, sharing draws across models."""
    digest, cases = read_panel(corpus)
    swap_digest, edited = read_panel(alternate)
    groups = [[ex, *swaps(ex)] for ex in cases]
    if edited != [alt for group in groups for alt in group[1:]]:
        raise ValueError("Alternate panel differs from the prescribed ordinal edits")
    values = np.empty((len(groups), len(pairs), len(CONDITIONS), 3))
    for m, (original, reversed_path) in enumerate(pairs):
        run, a = _scores(original, digest, cases)
        swap_run, b = _scores(reversed_path, swap_digest, edited)
        if run != swap_run:
            raise ValueError(f"Model or attention settings differ between {original} and {reversed_path}")
        scores = a | b
        for i, group in enumerate(groups):
            for c, condition in enumerate(CONDITIONS):
                values[i, m, c] = _conversation(group, scores, condition)

    rng = np.random.default_rng(SEED)
    weights = np.ones((RESAMPLES + 1, len(cases)))
    strata = {}
    for n in NEEDLES:
        idx = [i for i, group in enumerate(groups) if len(group) == n]
        if idx:
            strata[n] = idx
            k = len(idx)
            weights[1:, idx] = rng.multinomial(k, np.full(k, 1 / k), size=RESAMPLES)
    result = []
    for n, idx in [(None, list(range(len(cases)))), *strata.items()]:
        sizes = np.array([len(groups[i]) for i in idx])
        uniform_answers = float(np.mean(np.log2(sizes)))
        draws = np.einsum("dq,qmcs->dmcs", weights[:, idx] / len(idx), values[idx])
        short, full = draws[:, :, 0], draws[:, :, 1]
        metrics = dict(
            short_ce_bits=short[:, :, 0],
            full_ce_bits=full[:, :, 0],
            gain_bits=short[:, :, 0] - full[:, :, 0],
            short_accuracy=short[:, :, 1],
            full_accuracy=full[:, :, 1],
            accuracy_gain=full[:, :, 1] - short[:, :, 1],
            uniform_children_ce_bits=full[:, :, 2],
            full_minus_uniform_answers_bits=full[:, :, 0] - uniform_answers,
            full_minus_uniform_children_bits=full[:, :, 0] - full[:, :, 2],
        )
        for m, (path, _) in enumerate(pairs):
            row: SummaryRow = dict(
                model=str(path),
                needles=n,
                conversations=len(idx),
                requests=int(sizes.sum()),
                chance_accuracy=float(np.mean(1 / sizes)),
                uniform_answers_ce_bits=uniform_answers,
            )
            for name, sample in metrics.items():
                row[name] = asdict(_estimate(sample[:, m]))
                if m:
                    row["delta_" + name] = asdict(_estimate(sample[:, m] - sample[:, 0]))
            result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--swaps", required=True)
    parser.add_argument("--pair", required=True, action="append", nargs=2, type=Path, metavar=("ORIGINAL", "SWAPPED"))
    args = parser.parse_args()
    for row in summarize(args.corpus, args.swaps, args.pair):
        print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
