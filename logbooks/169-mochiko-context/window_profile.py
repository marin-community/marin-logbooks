# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Decompose 4K to 262K context gain on documents observed at all six windows.

    uv run python -m logbooks.169-mochiko-context.window_profile \
        --panel BOOKS262 MOCHIKO_BOOKS QWEN_BOOKS BOOKS65 \
        --panel CODE262 MOCHIKO_CODE QWEN_CODE CODE65 --qwen-two --compact

Use one d2048 conditional_bias score file per panel with guard 0, similarity
scale 16 and token losses. The combined policy uses .125 corrections in both
views. Optional Qwen two-view scoring requires measure --token-losses. The
optional 65K corpus checks common inputs only. All losses come from 262K
panels, with one continuation per document and a fixed inference recipe.

Each increment is shorter minus longer BPB. Contrasts subtract the reference
within every draw. Negative native-minus-Qwen increments contribute to a
Mochiko gain deficit. Signed increments sum to the total, including any
reversals. Late minus early compares 64K to full against 4K to 64K. Pool
bytes within each domain and weight book and code equally. Paired 95%
intervals resample documents, conditional on the models and panels.
"""

import argparse
import gzip
import json
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from .analysis import Estimate, Key, Score, _check_corpus, _check_match, _estimate, _select, read_scores
from .conditional_ensemble import _interval, _samples
from .policy_comparison import POLICIES, QWEN, STAGE_CAPS, _identity, _policies, _qwen_policies
from .prefix_swap import _hash

type Panel = tuple[Path, Path, Path] | tuple[Path, Path, Path, Path]
CAPS = STAGE_CAPS["ctx262k"]
WINDOWS = (*CAPS, "full")
MOCHIKO = ("mochiko_native", "mochiko_both")


@dataclass(frozen=True)
class Result:
    source: str
    n_docs: int
    target_bytes: int
    candidate: str
    reference: str | None
    bpb_4k: Estimate
    bpb_full: Estimate
    increments: dict[str, Estimate]
    gain_4k_to_64k: Estimate
    gain_64k_to_full: Estimate
    gain_4k_to_full: Estimate
    late_minus_early: Estimate


def _check_short(path: Path, scores: dict[Key, Score]) -> None:
    """Verify every long-panel document is also in the potentially larger 65K panel."""
    required = {(src, uid) for src, uid, cap in scores if cap == "full"}
    seen = set()
    with gzip.open(path, "rb") as stream:
        for row in map(json.loads, stream):
            doc = row["source"], row["uid"]
            if doc not in required:
                continue
            if doc in seen or _hash(row["target"]) != scores[*doc, "full"].target_hash:
                raise ValueError(f"Duplicate or different 65K target for {doc}")
            seen.add(doc)
            for cap in (*STAGE_CAPS["ctx65k"], "full"):
                longer = "64k" if cap == "full" else cap
                if cap not in row["prompts"] or _hash(row["prompts"][cap]) != scores[*doc, longer].prompt_hash:
                    raise ValueError(f"Different 65K {cap} history for {doc}")
    if required != seen:
        raise ValueError(f"Missing 65K counterpart for {min(required - seen)}")


def compare(panels: list[Panel], *, qwen_two: bool = False) -> list[Result]:
    """Compute paired levels and signed gain differences on complete six-window panels."""
    identities = None
    domains = {}
    qwen_names = QWEN if qwen_two else QWEN[:1]
    for corpus, mochiko, qwen, *short in panels:
        models = _identity(mochiko, "ctx262k"), _identity(qwen, "qwen")
        if models[0][0] != "d2048" or (identities is not None and models != identities):
            raise ValueError("Use the same d2048 and Qwen checkpoints and settings across panels")
        identities = models
        base = read_scores(mochiko)
        sources = sorted({row.source for row in base.values()})
        if not set(sources) <= {"book", "code"} or domains.keys() & set(sources):
            raise ValueError("Supply disjoint book and code panels")
        _check_corpus(corpus, base, CAPS, None, 0)
        if short:
            _check_short(short[0], base)
        policies = dict(zip(POLICIES, _policies(mochiko, base, 0.125), strict=True))
        files = [policies["native"], policies["both"]]
        if qwen_two:
            files.extend(_qwen_policies(qwen, base, CAPS))
        else:
            native = _select(qwen, CAPS, None)
            _check_match(base, native)
            files.append(native)
        samples = _samples(base, sources, list(CAPS), files)
        for source in sources:
            rows = [r for r in base.values() if r.source == source and r.condition == "full"]
            matrix = np.stack([samples[source][cap] for cap in WINDOWS], axis=-1)
            domains[source] = len(rows), sum(r.n_bytes for r in rows), matrix

    if "book" in domains and "code" in domains:
        (n, b, book), (m, c, code) = domains["book"], domains["code"]
        domains["book_code"] = n + m, b + c, (book + code) / 2

    results = []
    for source, (count, size, matrix) in domains.items():
        values = dict(zip((*MOCHIKO, *qwen_names), matrix.transpose(1, 2, 0), strict=True))
        pairs = [(name, None) for name in values] + [("mochiko_both", "mochiko_native")]
        pairs.extend((name, ref) for name in MOCHIKO for ref in qwen_names)
        for candidate, reference in pairs:
            draws = values[candidate] if reference is None else values[candidate] - values[reference]
            loss = dict(zip(WINDOWS, draws, strict=True))
            early = loss["4k"] - loss["64k"]
            late = loss["64k"] - loss["full"]
            results.append(
                Result(
                    source,
                    count,
                    size,
                    candidate,
                    reference,
                    bpb_4k=_estimate(loss["4k"]),
                    bpb_full=_estimate(loss["full"]),
                    increments={f"{a}_to_{b}": _estimate(loss[a] - loss[b]) for a, b in pairwise(WINDOWS)},
                    gain_4k_to_64k=_estimate(early),
                    gain_64k_to_full=_estimate(late),
                    gain_4k_to_full=_estimate(loss["4k"] - loss["full"]),
                    late_minus_early=_estimate(late - early),
                )
            )
    return results


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", action="append", type=Path, nargs="+", required=True, metavar="PATH")
    parser.add_argument("--qwen-two", action="store_true")
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args(argv)
    if any(len(group) not in (3, 4) for group in args.panel):
        parser.error("Supply --panel CORPUS262 MOCHIKO QWEN [CORPUS65]")
    rows = compare(args.panel, qwen_two=args.qwen_two)
    if args.compact:
        print(
            "source n contrast | BPB 4K | full | 4→16 | 16→32 | 32→64 | 64→128 | 128→262"
            " | 4→64 | 64→262 | 4→262 | late - early"
        )
    for row in rows:
        if args.compact:
            label = row.candidate if row.reference is None else f"{row.candidate} - {row.reference}"
            metrics = [
                row.bpb_4k,
                row.bpb_full,
                *row.increments.values(),
                row.gain_4k_to_64k,
                row.gain_64k_to_full,
                row.gain_4k_to_full,
                row.late_minus_early,
            ]
            print(f"{row.source} {row.n_docs} {label}", *map(_interval, metrics), sep=" | ")
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
