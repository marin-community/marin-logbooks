# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Counterfactual ordinal swaps on the frozen MRCR choice panel.

Build alternate prompts, run mrcr_choice score on them, then pair the scores
with the original choice files. For each original answer A and foil B, shift is
log2[P(A)/P(B) | ask A] minus log2[P(A)/P(B) | ask B] at their first differing
token. A fixed answer preference cancels. Positive movement can fall short of
correctly choosing both answers. The recent suffix can omit one or both turns.
"""

import argparse
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .analysis import ATTENTION_FIELDS, RESAMPLES, SEED, _estimate
from .long_agents import write_panel
from .mrcr_choice import CONDITIONS, NEEDLES, Choice, SummaryRow, read_panel

ORDINALS = ("1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th")
REQUEST = re.compile(
    r"\nUser: Prepend (?P<nonce>[a-zA-Z0-9]+) to the (?P<ordinal>1st|2nd|3rd|[4-8]th) "
    r"\(1 indexed\) [^\n]+\nAssistant: (?P=nonce)\Z"
)


def swaps(ex: Choice) -> list[Choice]:
    """Change just the final ordinal. Return requests in the original foil order."""
    full, short = ex.prompts["full"], ex.prompts["4k"]
    match = REQUEST.search(full)
    if not match or not full.endswith(short) or not short.endswith(match[0]):
        raise ValueError(f"Unrecognized or incomplete MRCR request for {ex.uid}")
    selected = ORDINALS.index(match["ordinal"])
    answers = ex.foils.copy()
    answers.insert(selected, ex.target)
    markers = [f"\nAssistant: {answer}\n" for answer in answers]
    positions = [full.find(marker) for marker in markers]
    if (
        selected >= len(answers)
        or any(full.count(marker) != 1 for marker in markers)
        or positions != sorted(set(positions))
    ):
        raise ValueError(f"Ambiguous answer order or incorrect ordinal for {ex.uid}")

    start, end = match.span("ordinal")
    result = []
    for i, answer in enumerate(answers):
        if i == selected:
            continue
        edited = full[:start] + ORDINALS[i] + full[end:]
        # All ordinals have three ASCII characters. Keep the exact same recent-history cut.
        result.append(
            replace(
                ex,
                uid=f"{ex.uid}/ask-{i + 1}",
                prompts={"full": edited, "4k": edited[-len(short) :]},
                target=answer,
                foils=answers[:i] + answers[i + 1 :],
                distance=None,  # The original target's distance belongs only to the official request.
            )
        )
    return result


def _scores(path: Path, digest: str, cases: list[Choice]) -> tuple[tuple, dict]:
    data = {}
    settings = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["uid"], row["condition"]
            if key in data or row["dataset_hash"] != digest:
                raise ValueError(f"Duplicate score or different panel for {key}")
            data[key] = row
            settings.add(tuple(row[k] for k in ("checkpoint", "size", *ATTENTION_FIELDS)))
    if len(settings) != 1 or data.keys() != {(ex.uid, c) for ex in cases for c in CONDITIONS}:
        raise ValueError(f"Mixed settings or incomplete choice scores in {path}")
    for ex in cases:
        for c in CONDITIONS:
            row = data[ex.uid, c]
            prefix = row["prefix_tokens"]
            pairs = np.asarray(row["logp_pairs"], dtype=np.float64)
            if (
                prefix != data[ex.uid, "full"]["prefix_tokens"]
                or len(prefix) != len(ex.foils)
                or pairs.shape != (len(prefix), 2)
                or not np.isfinite(pairs).all()
                or pairs.max() > 1e-4
            ):
                raise ValueError(f"Invalid choices for {ex.uid}")
    return settings.pop(), data


def _metrics(ex: Choice, alternatives: list[Choice], original: dict, edited: dict, condition: str) -> list[float]:
    forward = original[ex.uid, condition]
    odds = []
    for i, alt in enumerate(alternatives):
        reverse = edited[alt.uid, condition]
        j = alt.foils.index(ex.target)
        if (
            forward["prompt_tokens"] != reverse["prompt_tokens"]
            or forward["prefix_tokens"][i] != reverse["prefix_tokens"][j]
        ):
            raise ValueError(f"Different prediction position for {alt.uid}/{condition}")
        # The scorer always stores the requested token first, reversing the odds on the second request.
        a, b = forward["logp_pairs"][i]
        rb, ra = reverse["logp_pairs"][j]
        odds.append((a - b, rb - ra))
    margins = np.asarray(odds)
    return [
        margins.sum(axis=1).mean() / math.log(2),
        np.logaddexp(0, -margins).mean() / math.log(2),
        (0.5 + 0.5 * np.sign(margins)).mean(),
        (margins > 0).all(axis=1).mean(),
    ]


def summarize(corpus: str, alternate: str, pairs: Sequence[tuple[Path, Path]]) -> list[dict]:
    """Average within official query, then bootstrap queries jointly within needle counts."""
    digest, cases = read_panel(corpus)
    swap_digest, modified = read_panel(alternate)
    groups = [swaps(ex) for ex in cases]
    if modified != [alt for group in groups for alt in group]:
        raise ValueError("Alternate panel differs from the prescribed ordinal edits")
    values = np.empty((len(cases), len(pairs), len(CONDITIONS), 4))
    for m, (original, edited) in enumerate(pairs):
        run, a = _scores(original, digest, cases)
        swap_run, b = _scores(edited, swap_digest, modified)
        if run != swap_run:
            raise ValueError(f"Model or attention settings differ between {original} and {edited}")
        for i, ex in enumerate(cases):
            for c, name in enumerate(CONDITIONS):
                values[i, m, c] = _metrics(ex, groups[i], a, b, name)

    rng = np.random.default_rng(SEED)
    weights = np.ones((RESAMPLES + 1, len(cases)))
    strata = {}
    for n in NEEDLES:
        idx = [i for i, ex in enumerate(cases) if ex.needles == n]
        if idx:
            strata[n] = idx
            k = len(idx)
            weights[1:, idx] = rng.multinomial(k, np.full(k, 1 / k), size=RESAMPLES)
    result = []
    for n, idx in [(None, list(range(len(cases)))), *strata.items()]:
        samples = np.einsum("dq,qmcs->dmcs", weights[:, idx] / len(idx), values[idx])
        metrics = {"full_minus_short_shift_bits": samples[:, :, 1, 0] - samples[:, :, 0, 0]}
        for c, condition in enumerate(("short", "full")):
            for k, metric in enumerate(("shift_bits", "ce_bits", "accuracy", "both_correct")):
                metrics[f"{condition}_{metric}"] = samples[:, :, c, k]
        for m, (path, _) in enumerate(pairs):
            row: SummaryRow = dict(
                model=str(path), needles=n, queries=len(idx), comparisons=sum(len(groups[i]) for i in idx)
            )
            for name, draws in metrics.items():
                row[name] = asdict(_estimate(draws[:, m]))
                if m:
                    row["delta_" + name] = asdict(_estimate(draws[:, m] - draws[:, 0]))
            result.append(row)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--corpus", required=True, help="Original mrcr_choice panel")
    build.add_argument("--out", type=Path, required=True)
    analyze = commands.add_parser("analyze")
    analyze.add_argument("--corpus", required=True)
    analyze.add_argument("--swaps", required=True)
    analyze.add_argument("--pair", required=True, action="append", nargs=2, type=Path, metavar=("ORIGINAL", "SWAPPED"))
    args = parser.parse_args()
    if args.command == "build":
        _, cases = read_panel(args.corpus)
        edited = [alt for ex in cases for alt in swaps(ex)]
        print("alternate requests", len(edited), "dataset_hash", write_panel(args.out, edited))
    else:
        for row in summarize(args.corpus, args.swaps, args.pair):
            print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
