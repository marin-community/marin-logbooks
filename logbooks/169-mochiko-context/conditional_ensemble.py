# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pair conditional corrections with a frozen causal mixture of two context windows.

Run conditional_bias with --token-losses and --conditions 4k full, optionally
including 16k, 32k, 64k and 128k. Use --history-guard 0 on both commands
for the 262K panels. For each longer cap, mix just 4K and that cap, starting
from a fresh prior for every document. Both views use the same coefficients.
The short loss for each combination is its own corrected or native 4K loss.
G64 subtracts full BPB from 64K BPB. All deltas subtract the native control.

The report pools bytes within sources, weights book and code equally, and
resamples documents jointly across all variants. Negative loss changes and
positive gain changes favor the candidate. Use --compact for a text table.
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, Key, Score, _check_corpus, _draws, _estimate, read_scores
from .conditional_report import ARMS, TEMPERATURE, _columns, add_controls
from .history_ensemble import Rule, _losses, causal_bits
from .residual_report import CAPS, GUARD

RULE = Rule(0.5, 0.25, 0.9375)
BLENDS = ("blend_0125", "primary")
BLEND_ARMS = {ARMS[name][0]: name for name in BLENDS}
LONG_CAPS = ("64k", "128k")


@dataclass(frozen=True)
class Result:
    source: str
    method: str
    coefficient: float
    short: Estimate
    full: Estimate
    gain: Estimate
    delta_4k: Estimate
    delta_16k: Estimate | None
    delta_32k: Estimate | None
    delta_full: Estimate
    delta_gain: Estimate
    full_minus_ensemble: Estimate
    bpb_64k: Estimate | None
    delta_64k: Estimate | None
    bpb_128k: Estimate | None
    delta_128k: Estimate | None
    g64: Estimate | None
    delta_g64: Estimate | None


def _token_losses(path: Path, base: dict[Key, Score], guard: int, temperature: float):
    # Reuse the conditional metadata, history size and native per-token consistency checks.
    totals = _columns(path, base, guard, temperature)
    try:
        native = _losses(path, base)
    except KeyError as error:
        raise ValueError("Run conditional_bias with --token-losses") from error
    corrected = {name: {} for name in BLENDS}
    with path.open() as rows:
        for row in map(json.loads, rows):
            key = row["source"], row["uid"], row["condition"]
            conditional = row["conditional"]
            if "token_delta_bits" not in conditional:
                raise ValueError(f"Missing conditional --token-losses for {key}")
            delta = np.asarray(conditional["token_delta_bits"], dtype=np.float64)
            if delta.shape != (base[key].n_tokens, len(ARMS)) or not np.isfinite(delta).all():
                raise ValueError(f"Invalid conditional token grid for {key}")
            expected = [totals[name][key].bits for name in ARMS]
            if not np.allclose(delta.sum(axis=0), expected, atol=1e-8, rtol=1e-10):
                raise ValueError(f"Inconsistent per-token correction for {key}")
            if conditional["bank"] == 0 and delta.any():
                raise ValueError(f"Correction without prompt history for {key}")
            for name in BLENDS:
                corrected[name][key] = native[key] + delta[:, tuple(ARMS).index(name)]
    return native, corrected


def _variants(base: dict[Key, Score], native, corrected):
    variants = {}
    for name, tokens in [(None, native), *corrected.items()]:
        coefficient = ARMS[name][0] if name else 0.0
        single = base if name is None else {k: replace(v, bits=float(tokens[k].sum())) for k, v in base.items()}
        mixed = single.copy()
        for key, row in base.items():
            if row.condition == "4k":
                continue
            short = tokens[row.source, row.uid, "4k"]
            # Each updated predictor competes using its own previous token losses.
            bits = causal_bits(np.stack((short, tokens[key])), RULE)[1]
            mixed[key] = replace(row, bits=float(bits.sum()))
        variants["bias" if name else "native", coefficient] = single
        variants["both" if name else "ensemble", coefficient] = mixed
    return variants


def _panel(scores: Path, corpus: Path, per_source: int):
    base = read_scores(scores)
    sources = sorted({row.source for row in base.values()})
    caps = {row.condition for row in base.values()} - {"full"}
    if not set(sources) <= set(NATURAL) or not {"4k"} <= caps <= {*CAPS, *LONG_CAPS}:
        raise ValueError("Expected natural 4k/full pairs with optional 16k, 32k, 64k and 128k views")
    _check_corpus(corpus, base, sorted(caps), sources, per_source)
    return base, sources, sorted(caps)


def _samples(base: dict[Key, Score], sources: list[str], caps: list[str], files: list[dict[Key, Score]]):
    samples = {}
    for source in sources:
        docs = sorted(uid for src, uid, cap in base if src == source and cap == "full")
        views = {}
        for cap in caps:
            if any((source, uid, cap) not in base for uid in docs):
                raise ValueError(f"Missing {cap} view for {source}")
            rows = [base[source, uid, cap] for uid in docs]
            # Identical sorted UIDs and source-specific seed pair every cap on each draw.
            paired = _draws(rows, files, RESAMPLES, SEED)["micro"]
            views[cap], views["full"] = paired[:, ::2], paired[:, 1::2]
        samples[source] = views
    if {"book", "code"} <= set(sources):
        samples["book_code"] = {cap: (samples["book"][cap] + samples["code"][cap]) / 2 for cap in (*caps, "full")}
    return samples


def compare(scores: Path, corpus: Path, *, guard: int = GUARD, temperature: float = TEMPERATURE, per_source: int = 0):
    """Compute paired BPB changes for the native, bias-only, ensemble-only and combined methods."""
    base, sources, caps = _panel(scores, corpus, per_source)
    variants = _variants(base, *_token_losses(scores, base, guard, temperature))
    samples = _samples(base, sources, caps, list(variants.values()))

    results = []
    for source, sample in samples.items():
        short, full = sample["4k"], sample["full"]
        gain = short - full
        g64 = sample["64k"] - full if "64k" in caps else None
        changes = {cap: x - x[:, :1] for cap, x in sample.items()}
        # The first two methods are the fixed native and ensemble-only controls.
        for i, (method, coefficient) in enumerate(variants):
            results.append(
                Result(
                    source=source,
                    method=method,
                    coefficient=coefficient,
                    short=_estimate(short[:, i]),
                    full=_estimate(full[:, i]),
                    gain=_estimate(gain[:, i]),
                    delta_4k=_estimate(changes["4k"][:, i]),
                    delta_16k=_estimate(changes["16k"][:, i]) if "16k" in caps else None,
                    delta_32k=_estimate(changes["32k"][:, i]) if "32k" in caps else None,
                    delta_full=_estimate(changes["full"][:, i]),
                    delta_gain=_estimate(gain[:, i] - gain[:, 0]),
                    full_minus_ensemble=_estimate(full[:, i] - full[:, 1]),
                    bpb_64k=_estimate(sample["64k"][:, i]) if "64k" in caps else None,
                    delta_64k=_estimate(changes["64k"][:, i]) if "64k" in caps else None,
                    bpb_128k=_estimate(sample["128k"][:, i]) if "128k" in caps else None,
                    delta_128k=_estimate(changes["128k"][:, i]) if "128k" in caps else None,
                    g64=_estimate(g64[:, i]) if g64 is not None else None,
                    delta_g64=_estimate(g64[:, i] - g64[:, 0]) if g64 is not None else None,
                )
            )
    return results


def _interval(x: Estimate | None) -> str:
    if x is None:
        return "-"
    return f"{x.value:+.6f} [{x.low:+.6f},{x.high:+.6f}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=0)
    parser.add_argument("--compact", action="store_true")
    add_controls(parser)
    args = parser.parse_args()
    results = compare(
        args.scores, args.corpus, guard=args.history_guard, temperature=args.similarity_scale, per_source=args.per_source
    )
    extended = results[0].bpb_64k is not None or results[0].bpb_128k is not None
    if args.compact:
        extra = " | 64K | Δ64K | 128K | Δ128K | G64 | ΔG64" if extended else ""
        print(
            f"source method coefficient | Δ4K | Δ16K | Δ32K | Δfull | Δgain | full minus ensemble{extra} (paired 95% CI)"
        )
    for row in results:
        if args.compact:
            values = row.delta_4k, row.delta_16k, row.delta_32k, row.delta_full, row.delta_gain, row.full_minus_ensemble
            if extended:
                values += row.bpb_64k, row.delta_64k, row.bpb_128k, row.delta_128k, row.g64, row.delta_g64
            print(f"{row.source} {row.method} {row.coefficient:g}", *map(_interval, values), sep=" | ")
        else:
            print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
