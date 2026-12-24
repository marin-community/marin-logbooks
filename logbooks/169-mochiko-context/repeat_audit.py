# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU preflight for all three paired 262K shuffles at one width.

    uv run python -m logbooks.169-mochiko-context.repeat_audit --size d1024 --corpus PANEL ...

Each seed reads the first 64 updates from both registered mixtures. Exposure
uses the full arm's same-document predictor weights and strictly more than
64K, 128K or 192K visible keys, as in pool_audit. The fixed cuts retain the
same targets, including at cuts, and cap every predictor at 64K. Domains
refer to Harrier cluster groups. Duplicate counts compare entire token rows.
The overlap screen detects indexed 64-token target anchors, not paraphrases.
Only aggregate counts, fractions and digests leave the process.
"""

import argparse
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from contextlib import redirect_stdout
from itertools import combinations

import jax
import numpy as np
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import ArtifactStep, materialized_config
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.hero_recipe import HeroThroughputResult
from experiments.grug.moe_hero_ep.launch_h100_ladder_lce import LCE_65K, LCE_262K
from experiments.grug.moe_hero_ep.train import GrugRunConfig, build_train_dataset

from .direct_262 import SAVES
from .matched_continuation import D2048_65K_VERSION, DIRECT_65K
from .pool_audit import ANCHOR, Anchors, Exposure, panel_anchors
from .repeat_pilots import ORIGINAL_SEED, REPEAT_SEEDS, repeat_pilot
from .return_audit import named_rows
from .train import (
    AGENT_CLUSTER,
    CODE_CLUSTERS,
    PILOT_WINDOW,
    PUBLISHED_PREFIX,
    SAMPLE,
    Accelerator,
    Attention,
    History,
    LongMix,
    pilot,
)

SEEDS = (ORIGINAL_SEED, *REPEAT_SEEDS)
UPDATES = PILOT_WINDOW[-1]
CAPS = (64, 128, 192)
RowStream = Iterable[tuple[str, GrugLmExample]]


def _pilot(size: str, seed: int, arm: str) -> ArtifactStep[HeroThroughputResult]:
    saves = PILOT_WINDOW
    if seed == ORIGINAL_SEED:
        # Original runs also contain earlier or later saves. Keep their exact identities.
        saves = SAVES[size]
        if arm == "cut":
            last = 128 if size in ("d1536", "d2048") else 64
            saves = tuple(t for t in saves if t <= last)
    run = pilot(
        size,
        phase="262k",
        from_direct_65k=True,
        attention=Attention.INHERIT,
        mix=LongMix(16.0),
        accelerator=Accelerator.GB200 if size == "d2048" else Accelerator.H100,
        updates=saves[-1],
        at_update=saves[:-1],
        data_seed=seed,
        history={"full": History.DOCUMENT, "cut": History.CHUNKS_65K}[arm],
        version=D2048_65K_VERSION,
        wandb_mode="offline",
    )
    if run.name != f"grug/{repeat_pilot(size, seed, arm)}":
        raise ValueError("Unexpected training run for the requested width, shuffle and history")
    return run


def _rows(config: GrugRunConfig, seed: int, origin: int) -> Iterator[tuple[str, GrugLmExample]]:
    if (
        config.trainer.data_seed != seed
        or config.data.mixture_start_step != origin
        or config.model.max_seq_len != LCE_262K.seq_len
        or config.stop_step < origin + UPDATES
        or config.trainer.balance_attention_rows
    ):
        raise ValueError("Expected a complete, ordered 262K repeat from the direct 65K checkpoint")
    schedule = config.trainer.trainer.batch_schedule
    mixture = build_train_dataset(
        config.data, max_seq_len=config.model.max_seq_len, batch_schedule=schedule, key=jax.random.PRNGKey(seed)
    )
    yield from named_rows(mixture, schedule, origin, UPDATES)


def _segments(row: GrugLmExample) -> np.ndarray:
    mask = row.attn_mask
    ids = mask.segment_ids
    if (
        not mask.is_causal
        or mask.sliding_window is not None
        or ids is None
        or ids[0].shape != (LCE_262K.seq_len,)
        or not np.array_equal(ids[0], ids[1])
    ):
        raise ValueError("Expected causal self-attention with packed 262K segment IDs")
    return np.ascontiguousarray(ids[0], dtype="<i4")


def _check_boundaries(full: np.ndarray, cut: np.ndarray) -> None:
    # Check transitions independently of the training transform, including packed padding.
    if not np.array_equal(full < 0, cut < 0):
        raise ValueError("Padding changed across arms")
    changes = full[:-1] != full[1:]
    width = LCE_65K.seq_len
    changes[width - 1 :: width] |= full[width::width] >= 0
    if not np.array_equal(changes, cut[:-1] != cut[1:]):
        raise ValueError("Expected the document boundaries plus fixed 65K cuts")
    starts = np.r_[True, changes] & (cut >= 0)
    if np.any(np.diff(cut[starts]) <= 0):
        raise ValueError("Expected distinct ordered segments after each cut")


def _pair(full: RowStream, cut: RowStream, anchors: Anchors, expected_rows: int) -> tuple[dict, set[bytes]]:
    streams = {"full": hashlib.sha256(), "cut": hashlib.sha256()}
    exposure = Exposure()
    sources = Counter()
    domains: dict[str, dict[str, float]] = defaultdict(
        lambda: {"rows": 0, "active_weight": 0.0, **{f"after_{cap}k_weight": 0.0 for cap in CAPS}}
    )
    for (name, row), (other, control) in zip(full, cut, strict=True):
        if name != other or not re.fullmatch(r"c\d{2}q[0-4](/(long|short))?", name):
            raise ValueError("Expected the same ordered Harrier sources")
        tokens = np.ascontiguousarray(row.tokens, dtype="<i4")
        weights = np.ascontiguousarray(row.loss_weight, dtype="<f4")
        if tokens.shape != (LCE_262K.seq_len,) or not np.array_equal(tokens, control.tokens):
            raise ValueError("Token rows differ or have the wrong length")
        if weights.shape != tokens.shape or not np.array_equal(weights, control.loss_weight):
            raise ValueError("Target weights differ between arms")
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Invalid active loss mass")
        original, masked = _segments(row), _segments(control)
        _check_boundaries(original, masked)
        # Retain return_audit's exact ordered full-stream fingerprint.
        for arm, segments in (("full", original), ("cut", masked)):
            stream = streams[arm]
            stream.update(json.dumps([name, len(tokens)]).encode())
            stream.update(tokens)
            stream.update(segments)
            stream.update(weights)

        before, previous = exposure.active_weight, exposure.beyond.copy()
        exposure.add(row, anchors)
        sources[name] += 1
        cluster = name[:3]
        group = domains["code" if cluster in CODE_CLUSTERS else "agent" if cluster == AGENT_CLUSTER else "other"]
        group["rows"] += 1
        group["active_weight"] += exposure.active_weight - before
        for cap in CAPS:
            group[f"after_{cap}k_weight"] += exposure.beyond[cap] - previous.get(cap, 0.0)
    if exposure.rows != expected_rows or not exposure.active_weight:
        raise ValueError("Expected a complete paired stream with active targets")
    summary = dict(
        stream_sha256=streams["full"].hexdigest(),
        cut_stream_sha256=streams["cut"].hexdigest(),
        source_rows=sources,
        domains=dict(domains),
        exposure=dict(
            **exposure.summary(),
            active_weight=exposure.active_weight,
            **{f"after_{cap}k_weight": exposure.beyond[cap] for cap in CAPS},
        ),
    )
    return summary, exposure.row_ids


def audit(pairs: dict[int, tuple[RowStream, RowStream]], anchors: Anchors, *, expected_rows: int) -> dict:
    """Check paired streams one seed at a time and count cross-seed token duplicates."""
    panel = hashlib.sha256()
    for span, labels in sorted(anchors.spans.items()):
        for source, uid in labels:
            if source not in ("book", "code", "agent", "mrcr") or not re.fullmatch(r"[0-9a-f]{64}", uid):
                raise ValueError("Expected evaluation domains and hashed overlap identities")
        panel.update(span)
        panel.update(json.dumps(sorted(labels)).encode())
    if set(pairs) != set(SEEDS):
        raise ValueError("Expected the original and both additional 262K shuffle seeds")
    reports, ids = {}, {}
    overlap = set()
    for seed in SEEDS:
        reports[seed], ids[seed] = _pair(*pairs[seed], anchors, expected_rows)
        overlap.update(reports[seed]["exposure"]["overlap_hashes"])
    return dict(
        anchors=len(anchors.spans),
        anchor_tokens=ANCHOR,
        anchors_sha256=panel.hexdigest(),
        seeds=reports,
        distinct_streams=len({s["stream_sha256"] for s in reports.values()}),
        shared_unique_rows={f"{a}_{b}": len(ids[a] & ids[b]) for a, b in combinations(SEEDS, 2)},
        shared_all_seeds=len(set.intersection(*ids.values())),
        overlap_hashes=sorted(overlap),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=DIRECT_65K, required=True)
    parser.add_argument("--corpus", nargs="+", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    origin = DIRECT_65K[args.size][1]
    with jax.default_device(jax.devices("cpu")[0]), redirect_stdout(io.StringIO()):
        configs = {
            (seed, arm): materialized_config(_pilot(args.size, seed, arm), PUBLISHED_PREFIX)
            for seed in SEEDS
            for arm in ("full", "cut")
        }
        reference = configs[ORIGINAL_SEED, "full"]
        anchors = panel_anchors(reference.data.the_tokenizer, args.corpus)
        schedule = reference.trainer.trainer.batch_schedule
        pairs = {
            seed: (_rows(configs[seed, "full"], seed, origin), _rows(configs[seed, "cut"], seed, origin))
            for seed in SEEDS
        }
        expected = schedule.global_data_offset_by_step(origin + UPDATES) - schedule.global_data_offset_by_step(origin)
        report = audit(pairs, anchors, expected_rows=expected)
    report.update(size=args.size, origin=origin, updates=UPDATES, sample_version=SAMPLE.version)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
