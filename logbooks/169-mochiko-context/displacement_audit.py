# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Preflight two rotations of the same 64 direct 262K training batches on CPU.

    uv run python -m logbooks.169-mochiko-context.displacement_audit --size d1024 --corpus PANEL ...

Use --near-window recent64 for 4,224 to 65,440 token gaps for both the
original and relocated near mentions. This keeps the entire near passage
visible at 64K and outside 4K. The original 8 to 32 Ki band remains the default.
At d1024 pass --data-seed 262145 for the registered paired repeat. Omitting
the seed reproduces the original audit, including its overlap check.

Pass the seven evaluation panels used for return_audit. The plan sees only
training text. Check exact 64-token target anchors afterwards and retain only
aggregate counts and stream digests. Fragments are distinct contiguous packed
texts. Training domains group Harrier clusters. Other includes all remaining
clusters, including non-book text.

The support gate requires 2,048 distinct queries across 128 fragments, with
128 queries across 32 fragments in each of code and other. Reject repeated
queries or training rows and any new or touched evaluation anchors. A known
unchanged overlap still needs exclusion from evaluation. These screens do
not establish that a mention is informative or rule out near duplicates.
"""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

import jax
import numpy as np
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import materialized_config
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest
from experiments.grug.moe_hero_ep.train import build_train_dataset

from .displacement import (
    DOSE_LIMIT,
    EXTRA,
    FAR,
    HISTORY,
    OFFSET,
    PASSAGE,
    RECENT,
    Arm,
    NearWindow,
    Pieces,
    Plan,
    piece_table,
    plan,
    transform,
)
from .pool_audit import ANCHOR, Anchors, Exposure, panel_anchors
from .return_audit import UPDATES, named_rows
from .tail import _predictor_ranges
from .train import (
    AGENT_CLUSTER,
    CODE_CLUSTERS,
    D2048_65K_VERSION,
    DIRECT_65K,
    DIRECT_262_SEED,
    MOVE_SEEDS,
    PUBLISHED_PREFIX,
    SAMPLE,
    Accelerator,
    Attention,
    LongMix,
    pilot,
)

SUPPORT = {"total": (2048, 128), "code": (128, 32), "other": (128, 32)}


def _id(tokens: np.ndarray) -> bytes:
    return hashlib.blake2b(tokens, digest_size=16).digest()


@dataclass
class _Stats:
    counts: Counter[str] = field(default_factory=Counter)
    active: float = 0.0
    max_dose: float = 0.0
    rows: set[bytes] = field(default_factory=set)
    fragments: set[bytes] = field(default_factory=set)
    queries: set[bytes] = field(default_factory=set)
    distances: dict[str, list[int]] = field(default_factory=lambda: {k: [] for k in ("original", "near", "far")})

    def add(self, other: "_Stats") -> None:
        self.counts.update(other.counts)
        self.active += other.active
        self.max_dose = max(self.max_dose, other.max_dose)
        self.rows.update(other.rows)
        self.fragments.update(other.fragments)
        self.queries.update(other.queries)
        for name, values in other.distances.items():
            self.distances[name].extend(values)

    def summary(self) -> dict:
        n = self.counts["targets"]
        return dict(
            **self.counts,
            distinct_changed_rows=len(self.rows),
            distinct_fragments=len(self.fragments),
            distinct_queries=len(self.queries),
            duplicate_queries=n - len(self.queries),
            active_weight=self.active,
            moved_weight=n * EXTRA,
            dose=n * EXTRA / self.active if self.active else None,
            max_fragment_dose=self.max_dose,
            whole_piece_fraction=self.counts["both_end_at_separator"] / n if n else None,
            distances={
                arm: dict(min=min(gaps), max=max(gaps), mean=sum(gaps) / len(gaps))
                for arm, gaps in self.distances.items()
                if gaps
            },
        )


def _check(
    row: GrugLmExample, selected: Plan, pieces: Pieces, outputs: dict[Arm, GrugLmExample], active: float
) -> _Stats:
    """Verify actual shifted labels, dose, rotations and distances against the unmodified row."""
    moves = selected.moves
    stats = _Stats(active=active, counts=selected.counts.copy())
    counts = stats.counts
    counts.update(rows=1, changed_rows=int(bool(moves)), targets=len(moves))
    if not moves:
        return stats
    tokens = np.ascontiguousarray(row.tokens, dtype="<i4")
    stats.rows.add(_id(tokens))
    weights = np.asarray(row.loss_weight)
    adjusted = np.asarray(outputs[Arm.FAR].loss_weight)
    if not np.array_equal(adjusted, outputs[Arm.NEAR].loss_weight) or np.any(adjusted < 0):
        raise ValueError("Expected identical nonnegative loss masks")
    increase = adjusted - weights
    jumps = (weights > 0) & (adjusted == 0)
    counts["masked_jumps"] = int(jumps.sum())
    if counts["masked_jumps"] != 6 * len(moves) or np.count_nonzero(increase > 0) != len(moves):
        raise ValueError("Expected six masked jumps and one boosted predictor per move")
    starts, stops = _predictor_ranges(row)
    near_band = selected.near_window.band
    edited = np.zeros(len(tokens), dtype=bool)
    documents = set()
    for move in moves:
        q, p = move.query, move.source + OFFSET
        i = int(np.searchsorted(starts, q, side="right") - 1)
        if i < 0 or q > stops[i] or q - RECENT < starts[i]:
            raise ValueError("Query crosses a packed boundary")
        documents.add(i)
        if min(move.source, move.near) < q - HISTORY or move.far + PASSAGE > q - HISTORY:
            raise ValueError("A passage crossed the 64K history boundary")
        for slot in (move.source, move.near, move.far):
            if (
                slot <= starts[i]
                or slot + PASSAGE > q - RECENT
                or edited[slot : slot + PASSAGE].any()
                or not (jumps[slot - 1] and jumps[slot + PASSAGE - 1])
            ):
                raise ValueError("Expected separate passages entirely before the recent query")
            edited[slot : slot + PASSAGE] = True
        if weights[q - 1] != 1 or increase[q - 1] != EXTRA or tokens[q] != tokens[p] or tokens[q - 1] == tokens[p - 1]:
            raise ValueError("Expected one weighted first token with different predecessors")
        if move.cue not in tokens[q - OFFSET : q - 1] or move.cue not in tokens[p - OFFSET : p - 1]:
            raise ValueError("Missing shared cue")
        kind = pieces.kind[tokens[q]]
        if not kind or (kind == 1 and not pieces.ends_separator[tokens[[p - 1, q - 1]]].all()):
            raise ValueError("A boosted label starts inside a word")
        counts[("after_separator", "space_prefixed", "underscore_prefixed")[kind - 1]] += 1
        counts["both_end_at_separator"] += int(pieces.starts_separator[tokens[[p + 1, q + 1]]].all())
        counts["same_follower"] += int(tokens[p + 1] == tokens[q + 1])
        stats.queries.add(_id(tokens[q - RECENT : q]))
        stats.distances["original"].append(q - p)
        if not near_band[0] <= q - p <= near_band[1]:
            raise ValueError("Original mention outside the near band")
    for i in documents:
        lo, hi = starts[i], stops[i]
        stats.fragments.add(_id(tokens[lo : hi + 1]))
        change = increase[lo:hi]
        dose = float(change[change > 0].sum(dtype=np.float64) / weights[lo:hi].sum(dtype=np.float64))
        if change.sum(dtype=np.float64) != 0 or dose > DOSE_LIMIT:
            raise ValueError("Displacement changed document weight or exceeded its budget")
        stats.max_dose = max(stats.max_dose, dose)
    for arm, out in outputs.items():
        after = np.asarray(out.tokens)
        if not np.array_equal(tokens[~edited], after[~edited]) or out.attn_mask is not row.attn_mask:
            raise ValueError("Changed a token or attention mask outside the intervention")
        for m in moves:
            q = m.query
            dst, other, band = (m.far, m.near, FAR) if arm == Arm.FAR else (m.near, m.far, near_band)
            for a, b in ((m.source, dst), (dst, other), (other, m.source)):
                if not np.array_equal(tokens[a : a + PASSAGE], after[b : b + PASSAGE]):
                    raise ValueError("Passage did not move intact")
            gap = q - (dst + OFFSET)
            if not band[0] <= gap <= band[1] or m.cue not in after[dst : dst + OFFSET - 1]:
                raise ValueError("Expected the old cue and label at the assigned distance")
            if not np.array_equal(after[q - RECENT : q + 2], tokens[q - RECENT : q + 2]):
                raise ValueError("Query or label changed")
            local = int(np.count_nonzero(after[q - HISTORY : q] == after[q]))
            counts[f"{arm}_local_copies"] += local
            counts[f"{arm}_intact_cues"] += 1
            if local != int(arm == Arm.NEAR):
                raise ValueError("Unexpected number of recent target copies")
            stats.distances[arm.value].append(gap)
    return stats


def _touches(tokens: np.ndarray, selected: Plan, anchors: Anchors) -> Counter[str]:
    """Check every anchor crossing a changed passage, the 4K query or its scored first token."""

    def hit(start: int, end: int) -> bool:
        return bool(anchors.matches(tokens[max(0, start - ANCHOR + 1) : end + ANCHOR - 1]))

    counts = Counter()
    for move in selected.moves:
        counts["boosted"] += int(hit(move.query, move.query + 1))
        counts["queries"] += int(hit(move.query - RECENT, move.query + 1))
        counts["passages"] += sum(hit(s, s + PASSAGE) for s in (move.source, move.near, move.far))
    return counts


def audit(
    rows: Iterable[tuple[str, GrugLmExample]],
    pieces: Pieces,
    anchors: Anchors,
    *,
    near_window: NearWindow = NearWindow.ORIGINAL,
) -> dict:
    """Apply both deterministic arms to the same training rows, screening overlaps only after selection."""
    exposure = Exposure()
    total = _Stats()
    domains = defaultdict(_Stats)
    touched = {name: Counter() for name in ("original", "far", "near")}
    added = {arm: set() for arm in Arm}
    stream, weights_hash = hashlib.sha256(), hashlib.sha256()
    texts = {arm: hashlib.sha256() for arm in Arm}
    for name, row in rows:
        if not re.fullmatch(r"c\d{2}q[0-4](/(long|short))?", name):
            raise ValueError("Expected a Harrier cell")
        selected = plan(row, pieces, near_window=near_window)
        outputs = {arm: transform(row, selected, arm) for arm in Arm}
        tokens = np.ascontiguousarray(row.tokens, dtype="<i4")
        segments = row.attn_mask.segment_ids
        assert segments is not None
        stream.update(json.dumps([name, len(tokens)]).encode())
        stream.update(tokens)
        stream.update(np.ascontiguousarray(segments[0], dtype="<i4"))
        stream.update(np.ascontiguousarray(row.loss_weight, dtype="<f4"))
        weights_hash.update(np.ascontiguousarray(outputs[Arm.FAR].loss_weight, dtype="<f4"))
        before = exposure.active_weight
        exposure.add(row, anchors)
        stats = _check(row, selected, pieces, outputs, exposure.active_weight - before)
        cluster = name[:3]
        domain = "code" if cluster in CODE_CLUSTERS else "agent" if cluster == AGENT_CLUSTER else "other"
        domains[domain].add(stats)
        total.add(stats)
        original = anchors.matches(tokens) if selected.moves and exposure.hits else set()
        if original:
            touched["original"].update(_touches(tokens, selected, anchors))
        for arm, out in outputs.items():
            after = np.ascontiguousarray(out.tokens, dtype="<i4")
            texts[arm].update(after)
            if selected.moves and (hits := anchors.matches(after)):
                touched[arm.value].update(_touches(after, selected, anchors))
                added[arm].update(hits - original)

    if not total.active or not exposure.sampled_spans:
        raise ValueError("No active training rows")
    summary = exposure.summary()
    del summary["overlap_hashes"]
    failures = []
    for name, (n_queries, n_docs) in SUPPORT.items():
        group = total if name == "total" else domains[name]
        if len(group.queries) < n_queries or len(group.fragments) < n_docs:
            failures.append(f"insufficient_{name}_support")
    if len(total.queries) != total.counts["targets"]:
        failures.append("duplicate_queries")
    if summary["repeated_rows"]:
        failures.append("repeated_rows")
    if any(added.values()) or any(sum(c.values()) for c in touched.values()):
        failures.append("affected_evaluation_anchors")
    lexicon = hashlib.sha256()
    for array in (pieces.kind, pieces.starts_separator, pieces.ends_separator, pieces.special):
        lexicon.update(array)
    panel = hashlib.sha256()
    for span in sorted(anchors.spans):
        panel.update(span)
    identity = dict(
        recipe_sha256=digest(near_window.recipe),
        lexicon_sha256=lexicon.hexdigest(),
        anchors_sha256=panel.hexdigest(),
        stream_sha256=stream.hexdigest(),
        tokens_sha256={arm: h.hexdigest() for arm, h in texts.items()},
        weights_sha256=weights_hash.hexdigest(),
    )
    if near_window != NearWindow.ORIGINAL:
        identity.update(near_window=near_window.value, near_band=near_window.band)
    return dict(
        **identity,
        fingerprint=digest(identity),
        exposure=summary,
        anchors=len(anchors.spans),
        added_overlap={arm: len(hits) for arm, hits in added.items()},
        touched=touched,
        total=total.summary(),
        domains={name: s.summary() for name, s in sorted(domains.items())},
        support_minima=SUPPORT,
        failures=failures,
        passed=not failures,
    )


def control_pilot(size: str, data_seed: int):
    """Build the unedited training stream, retaining the original d1024 audit as a control."""
    if data_seed not in (DIRECT_262_SEED, MOVE_SEEDS[size]):
        raise ValueError("Use the original seed or the d1024 paired repeat --data-seed 262145")
    return pilot(
        size,
        phase="262k",
        updates=UPDATES,
        at_update=(8, 16, 32),
        mix=LongMix(16.0),
        attention=Attention.INHERIT,
        from_direct_65k=True,
        accelerator=Accelerator.GB200 if size == "d2048" else Accelerator.H100,
        data_seed=data_seed,
        version=D2048_65K_VERSION,
        wandb_mode="offline",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", nargs="+", required=True)
    parser.add_argument("--size", choices=tuple(MOVE_SEEDS), required=True)
    parser.add_argument("--near-window", type=NearWindow, choices=list(NearWindow), default=NearWindow.ORIGINAL)
    parser.add_argument("--data-seed", type=int, default=DIRECT_262_SEED)
    args = parser.parse_args()
    run = control_pilot(args.size, args.data_seed)
    configure_coreweave_s3()
    config = materialized_config(run, PUBLISHED_PREFIX)
    origin = DIRECT_65K[args.size][1]
    seed = config.trainer.data_seed
    schedule = config.trainer.trainer.batch_schedule
    if config.data.mixture_start_step != origin or seed != args.data_seed or config.model.max_seq_len != 262144:
        raise ValueError("Expected the original direct 262K schedule with the requested seed")
    with jax.default_device(jax.devices("cpu")[0]):
        tokenizer = config.data.the_tokenizer
        pieces = piece_table(tokenizer.get_vocab(), tokenizer.all_special_ids)
        anchors = panel_anchors(tokenizer, args.corpus)
        mixture = build_train_dataset(
            config.data, max_seq_len=config.model.max_seq_len, batch_schedule=schedule, key=jax.random.PRNGKey(seed)
        )
        report = audit(named_rows(mixture, schedule, origin, UPDATES), pieces, anchors, near_window=args.near_window)
    if report["total"]["rows"] != 16 * UPDATES:
        raise ValueError("Expected 64 batches of 16 rows")
    report.update(size=args.size, origin=origin, updates=UPDATES, seed=seed, sample_version=SAMPLE.version)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
