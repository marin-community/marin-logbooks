# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU preflight for the direct 64-update 262K return and placebo policies.

    uv run python -m logbooks.169-mochiko-context.return_audit --size d1024 --corpus PANEL ...

Use the same frozen panels as pool_audit. Only aggregate statistics and
digests leave the process. Domains are Harrier training cluster groups.
"Other" includes all clusters outside the code/software and agent groups.
Dose is loss mass moved divided by all active same-document loss mass.
Enrichment compares the boosted blocks in each arm. "Same passage" means
the prior match occupies any of the 2,048-token regions in that block's cue.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import jax
import numpy as np
from levanter.data.mixture import MixtureDataset
from levanter.data.text.examples import GrugLmExample
from levanter.schedule import BatchSchedule
from marin.execution.lazy import materialized_config
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.train import build_train_dataset

from .curriculum import assignments
from .distant import PREFIX
from .passage_return import BLOCK, RECIPE, Arm, Plan, cue_bounds, plan, weights_for
from .pool_audit import ANCHOR, Anchors, Exposure, panel_anchors
from .train import AGENT_CLUSTER, CODE_CLUSTERS, DIRECT_65K, PUBLISHED_PREFIX, SAMPLE, Attention, LongMix, pilot

UPDATES = 64


def named_rows(
    mixture: MixtureDataset[GrugLmExample], schedule: BatchSchedule, origin: int, updates: int
) -> Iterator[tuple[str, GrugLmExample]]:
    """Read the same rows as tail.mixture_rows, also retaining the actual source assignments."""
    first = mixture.first_readable_index()
    if first != schedule.global_data_offset_by_step(origin):
        raise ValueError("Training data and optimizer offsets disagree")
    stop = schedule.global_data_offset_by_step(origin + updates)
    streams = assignments(mixture, 0, stop - first) >> 16
    reader = mixture.as_sync_dataset()
    for step in range(origin, origin + updates):
        start = schedule.global_data_offset_by_step(step)
        end = schedule.global_data_offset_by_step(step + 1)
        batch = reader.get_batch(range(start, end))
        for source, row in zip(streams[start - first : end - first], batch, strict=True):
            yield mixture.dataset_index[int(source)], row


def _block_stats(evidence: Plan) -> Counter:
    """Count run starts wholly inside an assigned 128-label block, including misses in the denominator."""
    pairs = evidence.pairs
    result = Counter(
        eligible_coherent=evidence.eligible_coherent,
        eligible_dispersed=evidence.eligible_dispersed,
        pairs=len(pairs),
        placebo_flips=sum(not p.placebo_coherent for p in pairs),
    )
    starts = np.array([[p.coherent, p.dispersed] for p in pairs], dtype=np.intp).reshape(-1, 2)
    # Predictor i scores token i+1. The last fully observed four-gram starts at i+BLOCK-PREFIX+1.
    left, right = starts + 1, starts + BLOCK - PREFIX + 2
    lo, hi = np.searchsorted(evidence.onsets, [left, right])
    hits = np.searchsorted(evidence.hits, right) - np.searchsorted(evidence.hits, left)
    cue_lo, cue_hi = cue_bounds(evidence.onsets, starts)
    same = np.zeros_like(lo)
    for i, j in zip(*np.nonzero(hi > lo), strict=True):
        old = set(evidence.passages[cue_lo[i, j] : cue_hi[i, j]])
        same[i, j] = sum(k in old for k in evidence.passages[lo[i, j] : hi[i, j]])
    placebo = np.array([int(not p.placebo_coherent) for p in pairs], dtype=np.intp)
    indices = np.arange(len(pairs))
    for name, member in (("return", 0), ("dispersed", 1), ("placebo", placebo)):
        new = (hi - lo)[indices, member]
        result[f"{name}_new"] = int(new.sum())
        result[f"{name}_with_new"] = int(np.count_nonzero(new))
        result[f"{name}_same_passage"] = int(same[indices, member].sum())
        result[f"{name}_continuing"] = int(hits[indices, member].sum() - new.sum())
    return result


@dataclass
class _Stats:
    counts: Counter = field(default_factory=Counter)
    weight: float = 0.0
    moved_weight: float = 0.0

    def add(self, counts: Counter, active: float, moved: float) -> None:
        self.counts.update(counts)
        self.weight += active
        self.moved_weight += moved


def _summary(group: _Stats) -> dict:
    stats = group.counts
    n = stats["pairs"]
    primary, control = stats["return_new"], stats["placebo_new"]
    return dict(
        **stats,
        weight=group.weight,
        moved_weight=group.moved_weight,
        dose=group.moved_weight / group.weight if group.weight else None,
        new_per_block_difference=(primary - control) / n if n else None,
        new_ratio=primary / control if control else None,
        same_passage_per_block_difference=(
            (stats["return_same_passage"] - stats["placebo_same_passage"]) / n if n else None
        ),
    )


def audit(rows: Iterable[tuple[str, GrugLmExample]], anchors: Anchors) -> dict:
    """Audit both arms on one pass, including any upweighted part of an exact target anchor."""
    stream = hashlib.sha256()
    arms = {arm: hashlib.sha256() for arm in Arm}
    boosted = {arm: set() for arm in Arm}
    exposure = Exposure()
    totals = _Stats()
    domains = defaultdict(_Stats)
    clusters = defaultdict(_Stats)
    for name, row in rows:
        if not re.fullmatch(r"c\d{2}q[0-4](/(long|short))?", name) or row.attn_mask.segment_ids is None:
            raise ValueError("Expected a Harrier cell and document-level segment IDs")
        tokens = np.ascontiguousarray(row.tokens, dtype="<i4")
        weights = np.ascontiguousarray(row.loss_weight, dtype="<f4")
        stream.update(json.dumps([name, len(tokens)]).encode())
        stream.update(tokens)
        stream.update(np.ascontiguousarray(row.attn_mask.segment_ids[0], dtype="<i4"))
        stream.update(weights)

        before = exposure.active_weight
        exposure.add(row, anchors)
        active = exposure.active_weight - before
        evidence = plan(row)
        stats = _block_stats(evidence)
        stats.update(rows=1, changed_rows=int(bool(evidence.pairs)))
        overlap = evidence.pairs and exposure.hits and anchors.matches(tokens)
        moved = 0.0
        for arm in Arm:
            if not evidence.pairs:
                arms[arm].update(weights)
                continue
            after = weights_for(weights, evidence.pairs, arm)
            arms[arm].update(after)
            delta = after - weights
            mass = float(delta[delta > 0].sum(dtype=np.float64))
            if not np.isclose(mass, -delta[delta < 0].sum(dtype=np.float64), rtol=1e-7):
                raise ValueError("Training loss mass changed")
            if arm == Arm.RETURN:
                moved = mass
            elif not np.isclose(mass, moved, rtol=1e-7):
                raise ValueError("The placebo received a different dose")
            if overlap:
                for pair in evidence.pairs:
                    # Include anchors crossing either edge of the boosted targets.
                    first = pair.high(arm) + 1
                    span = tokens[max(0, first - ANCHOR + 1) : first + BLOCK + ANCHOR - 1]
                    boosted[arm].update(uid for _, uid in anchors.matches(span))
        cluster = name[:3]
        domain = "code" if cluster in CODE_CLUSTERS else "agent" if cluster == AGENT_CLUSTER else "other"
        for group in (totals, domains[domain], clusters[cluster]):
            group.add(stats, active, moved)

    if not totals.weight:
        raise ValueError("No active training rows")
    if any(not re.fullmatch(r"[0-9a-f]{64}", uid) for _, uid in exposure.hits):
        raise ValueError("Expected hashed evaluation identities")
    panel = hashlib.sha256()
    for span, labels in sorted(anchors.spans.items()):
        panel.update(span)
        panel.update(json.dumps(sorted(labels)).encode())
    identity = dict(
        recipe_sha256=digest(RECIPE),
        anchors_sha256=panel.hexdigest(),
        stream_sha256=stream.hexdigest(),
        weights_sha256={arm: hasher.hexdigest() for arm, hasher in arms.items()},
    )
    return dict(
        **identity,
        fingerprint=digest(identity),
        exposure=exposure.summary(),
        anchors=len(anchors.spans),
        boosted_overlap_hashes={arm: sorted(hits) for arm, hits in boosted.items()},
        total=_summary(totals),
        domains={name: _summary(values) for name, values in sorted(domains.items())},
        clusters={
            name: dict(
                moved_weight=group.moved_weight,
                **{k: group.counts[k] for k in ("rows", "pairs", "return_new", "placebo_new")},
            )
            for name, group in sorted(clusters.items())
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", nargs="+", required=True)
    parser.add_argument("--size", choices=("d1024", "d1536"), required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    run = pilot(
        args.size,
        phase="262k",
        updates=UPDATES,
        at_update=(8, 16, 32),
        mix=LongMix(16.0),
        attention=Attention.INHERIT,
        from_direct_65k=True,
        version="2026.12.23",
        wandb_mode="offline",
    )
    config = materialized_config(run, PUBLISHED_PREFIX)
    origin = DIRECT_65K[args.size][1]
    seed = config.trainer.data_seed
    if config.data.mixture_start_step != origin or seed != 262144 or config.model.max_seq_len != 262144:
        raise ValueError("Expected the original direct 262K schedule and seed")
    schedule = config.trainer.trainer.batch_schedule
    with jax.default_device(jax.devices("cpu")[0]):
        anchors = panel_anchors(config.data.the_tokenizer, args.corpus)
        mixture = build_train_dataset(
            config.data, max_seq_len=config.model.max_seq_len, batch_schedule=schedule, key=jax.random.PRNGKey(seed)
        )
        report = audit(named_rows(mixture, schedule, origin, UPDATES), anchors)
    expected = schedule.global_data_offset_by_step(origin + UPDATES) - schedule.global_data_offset_by_step(origin)
    if report["total"]["rows"] != expected:
        raise ValueError("Incomplete training stream")
    report.update(size=args.size, origin=origin, updates=UPDATES, seed=seed, sample_version=SAMPLE.version)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
