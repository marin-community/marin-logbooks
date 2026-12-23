# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare frozen 65K policies on the same documents across two training recipes.

Use --panel CORPUS STANDARD JOINT once per disjoint group of domains. Both
scores must include conditional token losses at 4K, 16K, 32K and full with
history guard zero and similarity scale 16. The ensemble pairs 4K with each
longer view independently. G4 and G16 subtract full BPB from the respective
shorter BPB. A null reference gives levels. Differences are candidate minus
reference, so lower loss and higher gain favor the candidate.

Pool bytes within domains and average book and code equally. Paired 95%
intervals resample documents, conditioning on the two checkpoints.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import (
    NATURAL,
    RESAMPLES,
    SEED,
    Estimate,
    Key,
    Score,
    _check_corpus,
    _check_match,
    _draws,
    _estimate,
    attention_settings,
    read_scores,
)
from .conditional_ensemble import BLENDS, _interval, _token_losses, _variants
from .conditional_report import ARMS, TEMPERATURE
from .corpus import TOKENIZER_REVISION
from .residual_report import CAPS

type Panel = tuple[Path, Path, Path]
BLEND = {ARMS[name][0]: name for name in BLENDS}
POLICIES = ("native", "bias", "ensemble", "both")
NAMES = tuple(f"{recipe}_{policy}" for recipe in ("standard", "joint") for policy in POLICIES)
COMPARISONS = (
    *((name, None) for name in NAMES),
    *((name, "standard_native") for name in NAMES[1:]),
    *((f"joint_{policy}", f"standard_{policy}") for policy in POLICIES[1:]),
    ("joint_both", "joint_native"),
)


@dataclass(frozen=True)
class Result:
    source: str
    n_docs: int
    size: str
    coefficient: float
    candidate: str
    reference: str | None
    bpb_4k: Estimate
    bpb_16k: Estimate
    bpb_32k: Estimate
    bpb_full: Estimate
    g4: Estimate
    g16: Estimate


def _identity(path: Path) -> tuple:
    with path.open() as rows:
        identities = {
            (r.get("size"), r.get("checkpoint"), r.get("tokenizer_revision"), *attention_settings(r))
            for r in map(json.loads, rows)
        }
    if len(identities) != 1:
        raise ValueError(f"Mixed model or tokenizer in {path}")
    (identity,) = identities
    size, checkpoint, revision, stage, *_ = identity
    if not size or not checkpoint or stage != "ctx65k" or revision != TOKENIZER_REVISION:
        raise ValueError(f"Expected a 65K checkpoint and pinned tokenizer in {path}")
    return identity


def _policies(path: Path, base: dict[Key, Score], coefficient: float):
    native, corrected = _token_losses(path, base, guard=0, temperature=TEMPERATURE)
    arm = BLEND[coefficient]
    variants = _variants(base, native, {arm: corrected[arm]})
    return [variants[method, coefficient if method in ("bias", "both") else 0.0] for method in POLICIES]


def _samples(source: str, files: list[dict[Key, Score]]) -> tuple[int, np.ndarray]:
    base = files[0]
    docs = sorted(uid for src, uid, cap in base if src == source and cap == "full")
    views = {}
    for cap in CAPS:
        if any((source, uid, cap) not in base for uid in docs):
            raise ValueError(f"Missing {cap} view for {source}")
        # Sorting and seeding by domain reproduces the same draw for every cap.
        rows = [base[source, uid, cap] for uid in docs]
        paired = _draws(rows, files, RESAMPLES, SEED)["micro"]
        views[cap], views["full"] = paired[:, ::2], paired[:, 1::2]
    full = views["full"]
    metrics = [views[cap] for cap in CAPS] + [full, views["4k"] - full, views["16k"] - full]
    return len(docs), np.stack(metrics, axis=-1)


def compare(panels: list[Panel], coefficient: float) -> list[Result]:
    """Return levels and paired differences for both recipes and all four policies."""
    if not panels or coefficient not in BLEND:
        raise ValueError("Provide at least one panel and choose coefficient 0.125 or 0.25")
    samples = {}
    identities = None
    for corpus, standard, joint in panels:
        pair = _identity(standard), _identity(joint)
        if pair[0][0] != pair[1][0] or (identities is not None and pair != identities):
            raise ValueError("Different model sizes or inconsistent checkpoints across panels")
        identities = pair
        a, b = read_scores(standard), read_scores(joint)
        _check_match(a, b)
        if any(row.n_tokens != b[key].n_tokens for key, row in a.items()):
            raise ValueError("Different target token counts")
        sources = {row.source for row in a.values()}
        if not sources <= set(NATURAL) or sources.intersection(samples):
            raise ValueError("Expected disjoint natural domains across panels")
        _check_corpus(corpus, a, CAPS, sorted(sources), 0)
        files = _policies(standard, a, coefficient) + _policies(joint, b, coefficient)
        for source in sorted(sources):
            samples[source] = _samples(source, files)

    if "book" in samples and "code" in samples:
        (n, book), (m, code) = samples["book"], samples["code"]
        samples["book_code"] = n + m, (book + code) / 2

    assert identities is not None
    results = []
    for source, (count, matrix) in samples.items():
        values = dict(zip(NAMES, matrix.transpose(1, 2, 0), strict=True))
        for candidate, reference in COMPARISONS:
            metrics = values[candidate] if reference is None else values[candidate] - values[reference]
            results.append(
                Result(source, count, identities[0][0], coefficient, candidate, reference, *map(_estimate, metrics))
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--panel", type=Path, nargs=3, action="append", required=True, metavar=("CORPUS", "STANDARD", "JOINT")
    )
    parser.add_argument("--coefficient", type=float, choices=tuple(BLEND), required=True)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    results = compare(args.panel, args.coefficient)
    if args.compact:
        print("source n size coefficient candidate minus reference | BPB 4K | 16K | 32K | full | G4 | G16 (95% CI)")
    for row in results:
        if args.compact:
            label = row.candidate if row.reference is None else f"{row.candidate} - {row.reference}"
            values = row.bpb_4k, row.bpb_16k, row.bpb_32k, row.bpb_full, row.g4, row.g16
            print(
                f"{row.source} {row.n_docs} {row.size} {row.coefficient:g} {label}", *map(_interval, values), sep=" | "
            )
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
