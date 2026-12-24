# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare two prefix exchanges offline.

    uv run python -m logbooks.169-mochiko-context.exchange_gap \
        --panel MARIN_CORPUS MARIN_ORIG MARIN_SWAPPED QWEN_CORPUS QWEN_ORIG QWEN_SWAPPED

Repeat --panel for a second domain. Use the same --recent cap here and
in prefix_swap build. By default the contrast is d2048 minus Qwen3.5-2B.
Cuts can differ by tokenizer on identical original text. With --native-pair
give A's three paths first and B's second, repeating the Marin corpus path.
Both checkpoints must have the same width and exact swapped prompts.
The contrast is A minus B. Benefit is swapped minus full BPB, distractor
cost is swapped minus recent BPB, and their difference is gain.

The primary includes intact rotations of three. Sensitivity keeps only pairs
with at most 4096 UTF-8 bytes of extra shared suffix in all four swaps. This
conservative bridge measure includes coincidentally shared text at the cut.
min_pair_bridge_bytes gives the smallest limit that admits a complete pair
before filtering. Empty sensitivities have null estimates and a reason.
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

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, _estimate
from .corpus import Example
from .mrcr_replication import QWEN, QWEN_REVISION
from .prefix_swap import RECENT, Model, Scores, blocks, verified_scores

BRIDGE_LIMIT = 4096
type Panel = tuple[Path, Path, Path, Path, Path, Path]


@dataclass(frozen=True)
class Block:
    documents: int
    target_bytes: int
    max_bridge_bytes: tuple[int, int]
    bits: np.ndarray


@dataclass(frozen=True)
class Cohort:
    source: str
    recent: str
    bridge_limit_bytes: int | None
    documents: int
    target_bytes: int
    blocks: int
    pairs: int
    trios: int
    max_bridge_bytes: dict[str, int]
    min_pair_bridge_bytes: int | None
    unavailable: str | None


@dataclass(frozen=True)
class Result(Cohort):
    mochiko: dict[str, Estimate] | None
    qwen: dict[str, Estimate] | None
    mochiko_minus_qwen: dict[str, Estimate] | None


@dataclass(frozen=True)
class NativeResult(Cohort):
    size: str
    a_checkpoint: str
    b_checkpoint: str
    a: dict[str, Estimate] | None
    b: dict[str, Estimate] | None
    a_minus_b: dict[str, Estimate] | None


def _bridges(group: list[Example], recent_label: str = "4k") -> int:
    """Verify a full cycle and measure the largest retained suffix beyond the recent cap."""
    full = [ex.prompts["full"] for ex in group]
    swap = [ex.prompts["swapped"] for ex in group]
    recent = [ex.prompts[recent_label] for ex in group]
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


def _read(corpus: Path) -> tuple[str, list[Example]]:
    digest = hashlib.sha256()
    examples = []
    with gzip.open(corpus, "rb") as stream:
        for line in stream:
            digest.update(line)
            examples.append(Example(**json.loads(line)))
    if len({ex.source for ex in examples}) != 1 or examples[0].source not in ("book", "code"):
        raise ValueError("Supply a separate exchange panel for each book or code domain")
    return digest.hexdigest(), examples


def _check_models(first: Scores, second: Scores, recent: str, native_pair: bool) -> None:
    a, b = first.model, second.model
    stages = ("ctx262k",) if recent == "64k" else ("ctx65k", "ctx262k")
    if a.stage not in stages:
        raise ValueError("Expected a native model with a longer window than the recent cap")
    if native_pair:
        if a.size != b.size or not a.size.startswith("d") or not a.size[1:].isdigit() or b.stage not in stages:
            raise ValueError("Expected two native checkpoints of the same size")
        if first.counts != second.counts:
            raise ValueError("Different prompt or target token counts across native models")
        manifests = {s.path: s for s in a.endpoints}
        if any(s.path in manifests and manifests[s.path] != s for s in b.endpoints):
            raise ValueError("Different manifests for the same shared checkpoint")
    elif a.size != "d2048" or (b.size, b.stage) != ("2B", "qwen"):
        raise ValueError("Expected d2048 then Qwen 2B")
    elif recent == "64k" and b.checkpoint != f"{QWEN}@{QWEN_REVISION}":
        raise ValueError("Expected the pinned Qwen3.5-2B Base revision for the 262K comparison")
    if (native_pair or recent == "64k") and first.original_hash != second.original_hash:
        raise ValueError("Different original corpus digests")


def _paired(panel: Panel, recent: str, native_pair: bool) -> tuple[str, tuple[Model, Model], list[Block]]:
    digest, left = _read(panel[0])
    right_digest, right = (digest, left) if panel[3] == panel[0] else _read(panel[3])
    first = verified_scores(left, digest, panel[1], panel[2], recent)
    second = verified_scores(right, right_digest, panel[4], panel[5], recent)
    _check_models(first, second, recent, native_pair)
    source = left[0].source
    paired = []
    for a, b in zip(blocks(left), blocks(right), strict=True):
        for x, y in zip(a, b, strict=True):
            if (x.source, x.uid, x.target) != (y.source, y.uid, y.target) or any(
                x.prompts[key] != y.prompts[key] for key in (recent, "full")
            ):
                raise ValueError("Mismatched source, document, continuation or original prompts")
            if native_pair and x.prompts["swapped"] != y.prompts["swapped"]:
                raise ValueError("Native models require the same exchanged prompt")
        totals = np.array(
            [
                [sum(scores.bits[source, ex.uid, cap] for ex in a) for cap in (recent, "full", "swapped")]
                for scores in (first, second)
            ]
        )
        bridge = _bridges(a, recent)
        paired.append(
            Block(
                len(a),
                sum(len(ex.target.encode()) for ex in a),
                (bridge, bridge if native_pair else _bridges(b, recent)),
                totals,
            )
        )
    return source, (first.model, second.model), paired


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


def compare(panels: Sequence[Panel], recent: str = "4k", *, native_pair: bool = False) -> list[Result | NativeResult]:
    """Pool bytes by source and compare both models on identical resampled exchanges."""
    if not 1 <= len(panels) <= 2:
        raise ValueError("Supply one or two panels")
    data = {}
    identity = None
    for panel in panels:
        source, models, units = _paired(panel, recent, native_pair)
        if source in data or (identity is not None and identity != models):
            raise ValueError("Expected disjoint domains with identical checkpoints and attention settings")
        identity = models
        data[source] = units

    assert identity is not None
    labels = ("a", "b") if native_pair else ("mochiko", "qwen")
    minimum = {
        s: min((max(b.max_bridge_bytes) for b in units if b.documents == 2), default=None) for s, units in data.items()
    }
    if len(data) == 2:
        # The equal-weight aggregate requires one qualifying pair per source.
        lower = list(minimum.values())
        minimum["book_code"] = None if None in lower else max(t for t in lower if t is not None)
    results: list[Result | NativeResult] = []
    for limit in (None, BRIDGE_LIMIT):
        selected = {
            s: [b for b in units if limit is None or (b.documents == 2 and max(b.max_bridge_bytes) <= limit)]
            for s, units in data.items()
        }
        draws = {s: _draws(s, units) for s, units in selected.items() if units}
        if len(draws) == 2:
            selected["book_code"] = selected["book"] + selected["code"]
            draws["book_code"] = (draws["book"] + draws["code"]) / 2
        elif len(data) == 2 and recent == "64k":
            selected["book_code"] = []
        for source, group in selected.items():
            first = second = delta = None
            maxima = {}
            unavailable = None
            if group:
                values = draws[source]
                first, second = _metrics(values[:, 0]), _metrics(values[:, 1])
                delta = _metrics(values[:, 0] - values[:, 1])
                maxima = {k: max(b.max_bridge_bytes[i] for b in group) for i, k in enumerate(labels)}
            elif source == "book_code":
                unavailable = "No qualifying pairs in " + ", ".join(sorted(data.keys() - draws.keys()))
            else:
                unavailable = (
                    "No two-document blocks" if minimum[source] is None else "Every pair exceeds the bridge limit"
                )
            pairs = sum(b.documents == 2 for b in group)
            cohort = dict(
                source=source,
                recent=recent,
                bridge_limit_bytes=limit,
                documents=sum(b.documents for b in group),
                target_bytes=sum(b.target_bytes for b in group),
                blocks=len(group),
                pairs=pairs,
                trios=len(group) - pairs,
                max_bridge_bytes=maxima,
                min_pair_bridge_bytes=minimum[source],
                unavailable=unavailable,
            )
            if native_pair:
                a, b = identity
                results.append(
                    NativeResult(
                        **cohort,
                        size=a.size,
                        a_checkpoint=a.checkpoint,
                        b_checkpoint=b.checkpoint,
                        a=first,
                        b=second,
                        a_minus_b=delta,
                    )
                )
            else:
                results.append(Result(**cohort, mochiko=first, qwen=second, mochiko_minus_qwen=delta))
    return results


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--panel",
        type=Path,
        nargs=6,
        action="append",
        required=True,
        metavar=("A_CORPUS", "A_ORIG", "A_SWAPPED", "B_CORPUS", "B_ORIG", "B_SWAPPED"),
    )
    parser.add_argument("--recent", choices=RECENT, default="4k")
    parser.add_argument("--native-pair", action="store_true", help="Compare native A minus native B at the same width")
    args = parser.parse_args(argv)
    for row in compare(args.panel, args.recent, native_pair=args.native_pair):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
