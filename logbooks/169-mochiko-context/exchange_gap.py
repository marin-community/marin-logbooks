# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare native d2048 and Qwen3.5-2B prefix exchanges offline.

    uv run python -m logbooks.169-mochiko-context.exchange_gap \
        --panel MARIN_CORPUS MARIN_ORIG MARIN_SWAPPED QWEN_CORPUS QWEN_ORIG QWEN_SWAPPED

Repeat --panel for a second domain. Supply the tokenizer-specific exchange
corpora built with prefix_swap --recent 4k. Benefit is swapped minus full BPB,
distractor cost is swapped minus 4K, and their difference is gain. Contrasts
are Mochiko minus Qwen. Cuts can differ by tokenizer, so these are effects of
the respective exchanges on identical original text.

The primary includes intact rotations of three. Sensitivity keeps only pairs
with at most 4096 UTF-8 bytes of extra shared suffix in all four swaps. This
conservative bridge measure includes coincidentally shared text at the cut.
Paired percentile intervals resample whole exchange blocks within each source.
They condition on the models and donor assignments.
"""

import argparse
import gzip
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import accumulate
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, _estimate, attention_settings
from .corpus import Example
from .prefix_swap import CONDITIONS, _bits, blocks

BRIDGE_LIMIT = 4096
type Panel = tuple[Path, Path, Path, Path, Path, Path]


@dataclass(frozen=True)
class Block:
    documents: int
    target_bytes: int
    max_bridge_bytes: tuple[int, int]
    bits: np.ndarray


@dataclass(frozen=True)
class Result:
    source: str
    bridge_limit_bytes: int | None
    documents: int
    target_bytes: int
    blocks: int
    max_bridge_bytes: dict[str, int]
    mochiko: dict[str, Estimate] | None
    qwen: dict[str, Estimate] | None
    mochiko_minus_qwen: dict[str, Estimate] | None


def _bridges(group: list[Example]) -> int:
    """Verify a full cycle of donor heads and measure the largest retained suffix beyond 4K."""
    full = [ex.prompts["full"] for ex in group]
    swap = [ex.prompts["swapped"] for ex in group]
    recent = [ex.prompts["4k"] for ex in group]
    # Each swap takes the preceding head and keeps its own tail. Its length
    # change fixes adjacent cuts relative to one another, even for unequal
    # token/character ratios. Choose the earliest mutually feasible cuts.
    offsets = list(accumulate(len(f) - len(s) for f, s in zip(full, swap, strict=True)))
    if offsets[-1]:
        raise ValueError("Donor exchange did not conserve the block's text length")
    start = 0
    bridges = []
    for f, s, r, offset in zip(full, swap, recent, offsets, strict=True):
        if not r or not f.endswith(r) or not s.endswith(r) or f == s:
            raise ValueError("Invalid exchange or changed recent suffix")
        backward = zip(reversed(f), reversed(s), strict=False)
        common = next((i for i, (a, b) in enumerate(backward) if a != b), min(len(f), len(s)))
        start = max(start, max(1, len(f) - common) - offset)
        bridges.append(len(f[len(f) - common : -len(r)].encode()))
    cuts = [start + offset for offset in offsets]
    for i, cut in enumerate(cuts):
        if cut > len(full[i]) - len(recent[i]) or swap[i] != full[i - 1][: cuts[i - 1]] + full[i][cut:]:
            raise ValueError("Swapped text does not match the prescribed donor rotation")
    return max(bridges)


def _read(corpus: Path, original: Path, swapped: Path):
    digest = hashlib.sha256()
    examples = []
    with gzip.open(corpus, "rb") as stream:
        for line in stream:
            digest.update(line)
            examples.append(Example(**json.loads(line)))
    groups = list(blocks(examples))
    if len({ex.source for ex in examples}) != 1 or examples[0].source not in ("book", "code"):
        raise ValueError("Supply a separate exchange panel for each book or code domain")
    source = examples[0].source
    bits = _bits(examples, digest.hexdigest(), original, swapped)
    # _bits already checks every matching row in both files for a single identity.
    with swapped.open() as stream:
        row = next(r for r in map(json.loads, stream) if r["source"] == source and r["condition"] == "swapped")
    identity = row["size"], row["checkpoint"], *attention_settings(row)
    return identity, groups, bits


def _paired(panel: Panel) -> tuple[str, tuple, list[Block]]:
    marin, left, m_bits = _read(*panel[:3])
    qwen, right, q_bits = _read(*panel[3:])
    if marin[0] != "d2048" or marin[2] not in ("ctx65k", "ctx262k") or (qwen[0], qwen[2]) != ("2B", "qwen"):
        raise ValueError("Expected d2048 then Qwen 2B")
    source = left[0][0].source
    paired = []
    for a, b in zip(left, right, strict=True):
        for x, y in zip(a, b, strict=True):
            if (x.source, x.uid, x.target) != (y.source, y.uid, y.target) or any(
                x.prompts[key] != y.prompts[key] for key in ("4k", "full")
            ):
                raise ValueError("Mismatched source, document, continuation or original prompts")
        totals = np.array(
            [[sum(bits[source, ex.uid, cap] for ex in a) for cap in CONDITIONS] for bits in (m_bits, q_bits)]
        )
        paired.append(Block(len(a), sum(len(ex.target.encode()) for ex in a), (_bridges(a), _bridges(b)), totals))
    return source, (marin, qwen), paired


def _draws(source: str, units: list[Block]) -> np.ndarray:
    rng = np.random.default_rng([SEED, NATURAL.index(source)])
    n = len(units)
    counts = np.ones((RESAMPLES + 1, n))
    counts[1:] = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)
    lengths = np.array([b.target_bytes for b in units])[:, None]
    totals = np.stack([b.bits.ravel() for b in units])
    return ((counts @ totals) / (counts @ lengths)).reshape(len(counts), 2, 3)


def _metrics(samples: np.ndarray) -> dict[str, Estimate]:
    short, full, swap = samples.T
    return dict(
        short=_estimate(short),
        full=_estimate(full),
        swapped=_estimate(swap),
        benefit=_estimate(swap - full),
        distractor_cost=_estimate(swap - short),
        gain=_estimate(short - full),
    )


def compare(panels: Sequence[Panel]) -> list[Result]:
    """Pool bytes by source and compare both models on identical resampled exchanges."""
    if not 1 <= len(panels) <= 2:
        raise ValueError("Supply one or two panels")
    data = {}
    identity = None
    for panel in panels:
        source, models, units = _paired(panel)
        if source in data or (identity is not None and identity != models):
            raise ValueError("Expected disjoint domains with identical checkpoints and attention settings")
        identity = models
        data[source] = units

    results = []
    for limit in (None, BRIDGE_LIMIT):
        selected = {
            s: [b for b in units if limit is None or (b.documents == 2 and max(b.max_bridge_bytes) <= limit)]
            for s, units in data.items()
        }
        draws = {s: _draws(s, units) for s, units in selected.items() if units}
        if len(draws) == 2:
            selected["book_code"] = selected["book"] + selected["code"]
            draws["book_code"] = (draws["book"] + draws["code"]) / 2
        for source, group in selected.items():
            m = q = delta = None
            maxima = {}
            if group:
                values = draws[source]
                m, q, delta = _metrics(values[:, 0]), _metrics(values[:, 1]), _metrics(values[:, 0] - values[:, 1])
                maxima = {k: max(b.max_bridge_bytes[i] for b in group) for i, k in enumerate(("mochiko", "qwen"))}
            results.append(
                Result(
                    source,
                    limit,
                    sum(b.documents for b in group),
                    sum(b.target_bytes for b in group),
                    len(group),
                    maxima,
                    m,
                    q,
                    delta,
                )
            )
    return results


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--panel",
        type=Path,
        nargs=6,
        action="append",
        required=True,
        metavar=("MARIN_CORPUS", "MARIN_ORIG", "MARIN_SWAPPED", "QWEN_CORPUS", "QWEN_ORIG", "QWEN_SWAPPED"),
    )
    for row in compare(parser.parse_args(argv).panel):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
