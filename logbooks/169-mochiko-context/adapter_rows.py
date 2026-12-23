# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Freeze identical training rows for the two query interventions in private, same-region storage."""

import argparse
import hashlib
import io
import json
from collections import Counter
from collections.abc import Iterable

import numpy as np
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import materialized_config
from rigging.filesystem.buckets import filesystem_for
from rigging.filesystem.s3_compat import configure_coreweave_s3

from .pool_audit import Anchors, panel_anchors
from .tail import _predictor_ranges, mixture_rows
from .train import PUBLISHED_PREFIX, Attention, LongMix, pilot

SEQUENCE = 65_536
UPDATES = 128


def intact_rows(
    stream: Iterable[GrugLmExample], anchors: Anchors, count: int
) -> tuple[np.ndarray, np.ndarray, Counter[str]]:
    """Take the first distinct full documents with no matching evaluation anchor."""
    totals = Counter()
    accepted = set()
    tokens = []
    weights = []
    for row in stream:
        totals["scanned"] += 1
        starts, stops = _predictor_ranges(row)
        if len(starts) != 1 or starts[0] != 0 or stops[0] != row.tokens.size - 1:
            totals["packed"] += 1
            continue
        ids = np.asarray(row.tokens, dtype=np.int32)
        digest = hashlib.sha256(ids.tobytes()).digest()
        if digest in accepted:
            totals["duplicates"] += 1
            continue
        if anchors.matches(ids):
            totals["overlap"] += 1
            continue
        accepted.add(digest)
        tokens.append(ids)
        weights.append(np.asarray(row.loss_weight, dtype=np.float32))
        if len(tokens) == count:
            totals["selected"] = count
            return np.stack(tokens), np.stack(weights), totals
    raise ValueError(f"Only found {len(accepted)} intact rows out of {totals['scanned']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    if not args.out.startswith(f"{PUBLISHED_PREFIX}/experiments/cg169/adapters/"):
        raise ValueError("The training rows must stay in the private experiment directory")
    fs, key = filesystem_for(args.out)
    if fs.exists(key):
        raise FileExistsError(args.out)
    config = materialized_config(
        pilot(
            "d768",
            phase="65k",
            updates=UPDATES,
            mix=LongMix(16.0),
            attention=Attention.GROWING,
            data_seed=args.seed,
            version="2026.12.23",
            wandb_mode="offline",
        ),
        PUBLISHED_PREFIX,
    )
    anchors = panel_anchors(config.data.the_tokenizer, args.corpus)
    schedule = config.trainer.trainer.batch_schedule
    budget = UPDATES * schedule.batch_size_at_step(config.data.mixture_start_step or 0)
    tokens, weights, totals = intact_rows(mixture_rows(config, rows=budget), anchors, args.rows)
    assert tokens.shape == weights.shape == (args.rows, SEQUENCE)
    with io.BytesIO() as buffer:
        np.savez_compressed(buffer, tokens=tokens, weights=weights)
        blob = buffer.getvalue()
    fs.pipe_file(key, blob)
    print(json.dumps(dict(totals, rows_sha256=hashlib.sha256(blob).hexdigest(), anchors=len(anchors.spans))), flush=True)


if __name__ == "__main__":
    main()
