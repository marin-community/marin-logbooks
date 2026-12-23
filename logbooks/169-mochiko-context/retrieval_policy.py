# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Add one raw 8K expert to the corrected 4K/full mixture on a fixed prior grid.

Repeat --panel CONDITIONAL RETRIEVAL CORPUS for disjoint domains. Match each
retrieval domain to conditional_bias --token-losses on the exact same trials.
The shared native losses must match token by token. The corrected 4K score
and optional corrected 4K/16K mixture stay fixed. G4 and
G16 subtract full loss from each of those controls. Deltas subtract the
corrected pair, except for comparisons to the other experts at the same mass.
Negative loss changes and positive gain changes favor the candidate. Paired
95% intervals resample documents, pooling bytes by source then averaging
book and code equally. Each grid entry is a separate comparison.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import Estimate, Key, _check_match, _estimate, read_scores
from .conditional_ensemble import BLEND_ARMS, _interval, _panel, _samples, _token_losses, _variants
from .conditional_report import TEMPERATURE, add_controls
from .policy_comparison import _identity
from .retrieval_ensemble import _checked_tokens, three_way_bits
from .retrieval_view import EXPERTS, NATIVE

MASSES = (1 / 8, 1 / 4, 1 / 2, 3 / 4)
GRID = tuple((mass, name) for mass in MASSES for name in EXPERTS)
type Panel = tuple[Path, Path, Path]


@dataclass(frozen=True)
class Result:
    source: str
    n_docs: int
    size: str
    coefficient: float
    expert: str
    mass: float
    short: Estimate
    bpb_16k: Estimate | None
    two_view: Estimate
    full: Estimate
    g4: Estimate
    g16: Estimate | None
    delta_4k: Estimate
    delta_16k: Estimate | None
    delta_full: Estimate
    delta_g4: Estimate
    delta_g16: Estimate | None
    delta_vs_random: Estimate
    delta_vs_contiguous: Estimate


def _prompt_counts(path: Path, sources: list[str]) -> dict[Key, int]:
    with path.open() as rows:
        return {
            (r["source"], r["uid"], r["condition"]): r["prompt_tokens"]
            for r in map(json.loads, rows)
            if r["source"] in sources and r["condition"] in NATIVE
        }


def _aligned(scores: Path, retrieval: Path, base, native):
    identity = _identity(scores)
    if identity != _identity(retrieval):
        raise ValueError("Inconsistent models or attention settings between the two files")
    extra = read_scores(retrieval)
    sources = sorted({r.source for r in extra.values()})
    if set(sources) - {"book", "code"} or {r.condition for r in extra.values()} != {*NATIVE, *EXPERTS}:
        raise ValueError("Expected all three retrieval_view experts and native controls for book/code")
    base = {k: r for k, r in base.items() if r.source in sources}
    shared = {k: r for k, r in base.items() if r.condition in NATIVE}
    _check_match(shared, {k: r for k, r in extra.items() if r.condition in NATIVE})
    if _prompt_counts(scores, sources) != _prompt_counts(retrieval, sources):
        raise ValueError("Different native prompt token counts")
    tokens = _checked_tokens(retrieval, extra)
    for key in shared:
        if not np.array_equal(tokens[key], native[key]):
            raise ValueError(f"Different native per-token losses for {key}")
    return identity, base, sources, tokens


def _policies(base, native, corrected, tokens, coefficient):
    arm = BLEND_ARMS[coefficient]
    pair = _variants(base, native, {arm: corrected[arm]})["both", coefficient]
    candidates = {entry: pair.copy() for entry in GRID}
    for key, row in pair.items():
        if row.condition != "full":
            continue
        short, full = (corrected[arm][row.source, row.uid, name] for name in NATIVE)
        for name in EXPERTS:
            bits = np.stack((short, full, tokens[row.source, row.uid, name]))
            for mass in MASSES:
                loss = three_way_bits(bits, mass=mass)
                candidates[mass, name][key] = replace(row, bits=float(loss.sum()))

    return [pair, *candidates.values()]


def compare(
    panels: list[Panel],
    coefficient: float,
    *,
    guard: int = 0,
    temperature: float = TEMPERATURE,
    per_source: int = 0,
) -> list[Result]:
    """Evaluate every prior and control using the same paired document draws."""
    if not panels or coefficient not in BLEND_ARMS:
        raise ValueError("Supply at least one panel and a coefficient of 0.125 or 0.25")
    samples = {}
    counts = Counter()
    identity = None
    for scores, retrieval, corpus in panels:
        base, _, caps = _panel(scores, corpus, per_source)
        native, corrected = _token_losses(scores, base, guard, temperature)
        model, base, sources, tokens = _aligned(scores, retrieval, base, native)
        if identity is not None and identity != model:
            raise ValueError("Different model fingerprints across panels")
        identity = model
        if set(sources).intersection(samples):
            raise ValueError("Use disjoint retrieval sources across panels")
        counts.update(row.source for row in base.values() if row.condition == "full")
        files = _policies(base, native, corrected, tokens, coefficient)
        group = _samples(base, sources, caps, files)
        samples.update((source, group[source]) for source in sources)
    if "book" in samples and "code" in samples:
        book, code = samples["book"], samples["code"]
        samples["book_code"] = {cap: (book[cap] + code[cap]) / 2 for cap in book.keys() & code.keys()}
        counts["book_code"] = counts["book"] + counts["code"]
    assert identity is not None
    results = []
    for source, sample in samples.items():
        short, full = sample["4k"], sample["full"]
        gain = short - full
        middle = sample.get("16k")
        gain16 = middle - full if middle is not None else None
        by_expert = dict(zip(GRID, full[:, 1:].T, strict=True))
        for i, (mass, name) in enumerate(GRID, 1):
            results.append(
                Result(
                    source=source,
                    n_docs=counts[source],
                    size=identity[0],
                    coefficient=coefficient,
                    expert=name,
                    mass=mass,
                    short=_estimate(short[:, i]),
                    bpb_16k=_estimate(middle[:, i]) if middle is not None else None,
                    two_view=_estimate(full[:, 0]),
                    full=_estimate(full[:, i]),
                    g4=_estimate(gain[:, i]),
                    g16=_estimate(gain16[:, i]) if gain16 is not None else None,
                    delta_4k=_estimate(short[:, i] - short[:, 0]),
                    delta_16k=_estimate(middle[:, i] - middle[:, 0]) if middle is not None else None,
                    delta_full=_estimate(full[:, i] - full[:, 0]),
                    delta_g4=_estimate(gain[:, i] - gain[:, 0]),
                    delta_g16=_estimate(gain16[:, i] - gain16[:, 0]) if gain16 is not None else None,
                    delta_vs_random=_estimate(full[:, i] - by_expert[mass, "random"]),
                    delta_vs_contiguous=_estimate(full[:, i] - by_expert[mass, "contiguous"]),
                )
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", required=True, action="append", nargs=3, type=Path, metavar=("CONDITIONAL", "RETRIEVAL", "CORPUS")
    )
    parser.add_argument("--coefficient", type=float, choices=tuple(BLEND_ARMS), required=True)
    parser.add_argument("--per-source", type=int, default=0)
    parser.add_argument("--compact", action="store_true")
    add_controls(parser)
    parser.set_defaults(history_guard=0)
    args = parser.parse_args()
    results = compare(
        args.panel,
        args.coefficient,
        guard=args.history_guard,
        temperature=args.similarity_scale,
        per_source=args.per_source,
    )
    if args.compact:
        print(
            "source docs size coeff expert mass | pair | full | G4 | G16 | Δfull | ΔG4 | ΔG16 "
            "| vs random | vs contiguous"
        )
    for row in results:
        if args.compact:
            values = (
                row.two_view,
                row.full,
                row.g4,
                row.g16,
                row.delta_full,
                row.delta_g4,
                row.delta_g16,
                row.delta_vs_random,
                row.delta_vs_contiguous,
            )
            label = f"{row.source} {row.n_docs} {row.size} {row.coefficient:g} {row.expert} {row.mass:g}"
            print(label, *map(_interval, values), sep=" | ")
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
