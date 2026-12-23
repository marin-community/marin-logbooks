# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Estimate how much BPB changes after scaling full-vs-recent logit differences."""

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .analysis import NATURAL, RESAMPLES, SEED, Estimate, _check_corpus, _draws, _estimate, _select


@dataclass(frozen=True)
class Adjustment:
    source: str
    scale: float
    full_bpb: Estimate
    gain: Estimate
    extra_gain: Estimate


def report(path: Path, corpus: Path, sources: tuple[str, ...] = NATURAL) -> list[Adjustment]:
    """Check both native endpoints and resample on the same examples across scales."""
    ref = _select(path, ["4k"], sources)
    _check_corpus(corpus, ref, ["4k"], sources, 0)
    scaled = {}
    with path.open() as stream:
        for item in map(json.loads, stream):
            source, uid, name = item["source"], item["uid"], item["condition"]
            if source not in sources or name != "full":
                continue
            bits = dict(item["context_scale_bits"])
            if not {0, 1} <= bits.keys() or len(bits) != len(item["context_scale_bits"]):
                raise ValueError("Expected a unique grid with both native scores")
            if scaled and scaled.keys() != bits.keys():
                raise ValueError("Different scale grids within one run")
            for endpoint, label in ((0, "4k"), (1, "full")):
                if not math.isclose(bits[endpoint], ref[source, uid, label].bits, rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError("Inconsistent native endpoint")
            if not scaled:
                scaled = {scale: ref.copy() for scale in sorted(bits)}
            key = source, uid, name
            for scale, value in bits.items():
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid total bits")
                scaled[scale][key] = replace(ref[key], bits=value)

    rows = []
    samples = {}
    for source in sources:
        short = [r for key, r in sorted(ref.items()) if key[0] == source and key[2] == "4k"]
        draws = _draws(short, list(scaled.values()), RESAMPLES, SEED)["micro"]
        samples[source] = draws.reshape(len(draws), len(scaled), 2)
    if set(NATURAL) <= samples.keys():
        samples["natural"] = np.mean([samples[k] for k in NATURAL], axis=0)
    if {"book", "code"} <= samples.keys():
        samples["book_code"] = (samples["book"] + samples["code"]) / 2
    for domain, values in samples.items():
        native = values[:, list(scaled).index(1), 1]
        for i, scale in enumerate(scaled):
            short, full = values[:, i].T
            rows.append(Adjustment(domain, scale, _estimate(full), _estimate(short - full), _estimate(native - full)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", choices=(*NATURAL, "mrcr"), default=NATURAL)
    args = parser.parse_args()
    for row in report(args.scores, args.corpus, tuple(args.sources)):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
