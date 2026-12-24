# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Audit paired replay on the first 64 direct 262K updates without filtering rows.

The dose counts all boosted labels on the original 128-token passage. Its
first label precedes any cue, leaving 127 within-passage continuation labels.
Clean support counts distinct passages with no complete earlier copy in the
original document and no complete copy in the far arm's recent 64K. V2 also
requires a novel 32-token opening in the original document. The existing cue
diagnostic still counts prior occurrences of the opening eight tokens.
"""

import argparse
import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass, field

import jax
import numpy as np
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import materialized_config
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .chunk_boundary import PERIODIC_BATCH as BATCH
from .pool_audit import ANCHOR, Anchors, Exposure, panel_anchors
from .repeat_audit import UPDATES, RowStream, _pilot, _rows, _segments
from .replay_span import BOOST, FAR, LENGTH, NEAR, PASSAGE, RECENT, REPLAY_RECIPE, START, Arm, Plan, plan, transform
from .tail import _predictor_ranges
from .tile_audit import _domain
from .train import DIRECT_65K, PUBLISHED_PREFIX, REPLAY_SEEDS, SAMPLE

ORIGINAL = "original"
STREAMS = (ORIGINAL, Arm.FAR.value, Arm.NEAR.value)
HISTORY = 65_536
CUE = 8
NOVEL_PREFIX = 32
DOSE = (0.005, 0.02)
MIN_CLEAN = 0.90
MIN_SPANS = 128
MIN_FRAGMENTS = 32


def _copies(document: np.ndarray, q: int) -> dict[str, int]:
    """Count token-aligned exact matches in one document, excluding the original start."""
    passage = document[q : q + PASSAGE]
    starts = np.flatnonzero(document[: len(document) - CUE + 1] == passage[0])
    for i in range(1, CUE):
        starts = starts[document[starts + i] == passage[i]]
    cues = starts[starts + CUE <= q]
    candidates = starts[(starts != q) & (starts + PASSAGE <= len(document))]
    # Bound temporary space on boilerplate with many identical opening tokens.
    windows = np.lib.stride_tricks.sliding_window_view(document, PASSAGE)
    exact = np.empty(len(candidates), dtype=bool)
    for start in range(0, len(candidates), 4096):
        block = slice(start, start + 4096)
        exact[block] = np.all(windows[candidates[block]] == passage, axis=1)
    prior = candidates[exact & (candidates + PASSAGE <= q)]
    return dict(
        copies=int(exact.sum()),
        prior=len(prior),
        recent=int(np.count_nonzero(prior >= q - HISTORY)),
        cues=len(cues),
        recent_cues=int(np.count_nonzero(cues >= q - HISTORY)),
    )


def _verify(
    row: GrugLmExample, selected: Plan, far: GrugLmExample, near: GrugLmExample, special_ids: Sequence[int]
) -> list[tuple[int, int]]:
    """Check both edits against the original and return the enclosing document of each event."""
    tokens = np.asarray(row.tokens)
    weight = np.asarray(row.loss_weight)
    if not np.isfinite(weight).all() or np.any(weight < 0) or selected.counts["events"] != len(selected.events):
        raise ValueError("Invalid supervision or event count")
    starts, stops = _predictor_ranges(row)
    occupied = np.zeros(LENGTH, dtype=bool)
    protected = np.zeros(LENGTH, dtype=bool)
    expected = weight.copy()
    changed = np.zeros(LENGTH, dtype=bool)
    a, b = np.asarray(far.tokens), np.asarray(near.tokens)
    documents = []
    for event in selected.events:
        q = event.source
        protected[q - RECENT : q + PASSAGE + 1] = True
    for event in selected.events:
        q, n, f, d = event.source, event.near, event.far, event.distractor
        i = int(np.searchsorted(stops, q))
        if i >= len(stops):
            raise ValueError("Source outside document")
        lo, end = int(starts[i]), int(stops[i]) + 1
        documents.append((lo, end))
        if not (
            q >= lo + START and FAR[0] <= q - f <= FAR[1] and NEAR[0] <= q - n <= NEAR[1] and d + PASSAGE + RECENT <= f
        ):
            raise ValueError("Invalid role distances")
        for r in (q, n, f, d):
            region = slice(r - 1, r + PASSAGE + 1)
            if (
                not lo < r < end - PASSAGE
                or occupied[region].any()
                or (r != q and protected[region].any())
                or np.any(weight[region] != 1)
                or np.isin(tokens[region], special_ids).any()
            ):
                raise ValueError("Invalid role or collision in a protected region")
            occupied[region] = True
        source, distractor = tokens[q : q + PASSAGE], tokens[d : d + PASSAGE]
        # Verify V2 independently on token indices, including the final possible
        # complete match at q - 32, before either edit can obscure a prior cue.
        history = tokens[lo:q]
        candidates = np.flatnonzero(history[: len(history) - NOVEL_PREFIX + 1] == source[0])
        for offset in range(1, NOVEL_PREFIX):
            if not len(candidates):
                break
            candidates = candidates[history[candidates + offset] == source[offset]]
        if len(candidates):
            raise ValueError("Repeated 32-token source prefix in the original document")
        if np.array_equal(source, distractor):
            raise ValueError("Distractor equals repeated passage")
        for slot, left, right in ((f, source, distractor), (n, distractor, source)):
            span = slice(slot, slot + PASSAGE)
            if not np.array_equal(a[span], left) or not np.array_equal(b[span], right):
                raise ValueError("Incorrect paired slot contents")
            changed[span] = True
            expected[slot - 1 : slot + PASSAGE] = 0
        expected[q - 1 : q + PASSAGE - 1] = BOOST

    if np.any(changed & protected):
        raise ValueError("Edit in the protected recent context")
    for output in (far, near):
        if (
            output.attn_mask is not row.attn_mask
            or output.tokens.shape != (LENGTH,)
            or np.any((np.asarray(output.tokens) != tokens) & ~changed)
            or not np.array_equal(output.loss_weight, expected)
        ):
            raise ValueError("Unexpected change to context, segmentation or target supervision")
    for lo, end in set(documents):
        predictors = slice(lo, end - 1)
        if expected[predictors].sum(dtype=np.float64) != weight[predictors].sum(dtype=np.float64):
            raise ValueError("Per-document active mass changed")
    return documents


def _touches(tokens: np.ndarray, selected: Plan, anchors: Anchors) -> bool:
    """Catch even a seam anchor or a new occurrence of an already-overlapping document."""
    for event in selected.events:
        for start in (event.source, event.near, event.far, event.distractor):
            lo = start - (RECENT if start == event.source else 1)
            region = tokens[max(0, lo - ANCHOR + 1) : start + PASSAGE + ANCHOR]
            if anchors.matches(region):
                return True
    return False


@dataclass
class _Coverage:
    counts: Counter[str] = field(default_factory=Counter)
    weight: float = 0.0
    spans: dict[bytes, set[bytes]] = field(default_factory=lambda: defaultdict(set))
    unclean: set[bytes] = field(default_factory=set)

    def summary(self) -> dict:
        clean = self.spans.keys() - self.unclean
        fragments = {doc for key in clean for doc in self.spans[key]}
        events = self.counts["events"]
        labels = events * PASSAGE
        return dict(
            **self.counts,
            active_weight=self.weight,
            supervised_targets=labels,
            continuation_targets=events * (PASSAGE - 1),
            boosted_weight=labels * BOOST,
            dose=labels * BOOST / self.weight if self.weight else 0.0,
            added_dose=labels * (BOOST - 1) / self.weight if self.weight else 0.0,
            duplicate_spans=events - len(self.spans),
            clean_spans=len(clean),
            clean_fragments=len(fragments),
            clean_fraction=len(clean) / len(self.spans) if self.spans else 0.0,
        )


def _support(
    selected: Plan,
    documents: list[tuple[int, int]],
    tokens: dict[str, np.ndarray],
    groups: tuple[_Coverage, _Coverage],
) -> None:
    counts = selected.counts.copy()
    counts.update(rows=1, changed_rows=int(bool(selected.events)))
    fragments = {
        bounds: hashlib.blake2b(tokens[ORIGINAL][slice(*bounds)], digest_size=16).digest() for bounds in set(documents)
    }
    for event, (lo, end) in zip(selected.events, documents, strict=True):
        q = event.source
        matches = {key: _copies(x[lo:end], q - lo) for key, x in tokens.items()}
        if not matches[Arm.FAR]["prior"] or not matches[Arm.NEAR]["recent"]:
            raise ValueError("Missing the intended copy")
        for key, values in matches.items():
            counts.update({f"{key}_{k}": v for k, v in values.items()})
        counts["same_cue_count"] += int(matches[Arm.FAR]["cues"] == matches[Arm.NEAR]["cues"])
        clean = not matches[ORIGINAL]["prior"] and not matches[Arm.FAR]["recent"]
        counts["clean_events"] += int(clean)
        span = hashlib.blake2b(tokens[ORIGINAL][q : q + PASSAGE], digest_size=16).digest()
        for group in groups:
            group.spans[span].add(fragments[lo, end])
            if not clean:
                group.unclean.add(span)
    for group in groups:
        group.counts.update(counts)


def audit(rows: RowStream, anchors: Anchors, special_ids: Sequence[int]) -> dict:
    """Score both fixed plans on every row. Never consult evaluation data during placement."""
    total = _Coverage()
    domains = {"code": _Coverage(), "noncode": _Coverage()}
    cells: dict[str, Counter[str]] = defaultdict(Counter)
    streams = {key: hashlib.sha256() for key in STREAMS}
    exposure = {key: Exposure() for key in STREAMS}
    touched: Counter[str] = Counter()
    for name, row in rows:
        group = domains["code" if _domain(name) == "code" else "noncode"]
        if row.tokens.shape != (LENGTH,) or row.loss_weight.shape != (LENGTH,):
            raise ValueError("Expected one 262K row")
        segments = _segments(row)
        selected = plan(row, special_ids)
        far = transform(row, selected, Arm.FAR)
        near = transform(row, selected, Arm.NEAR)
        documents = _verify(row, selected, far, near, special_ids)
        before = exposure[ORIGINAL].active_weight
        tokens = {}
        for key, example in zip(STREAMS, (row, far, near), strict=True):
            tokens[key] = np.ascontiguousarray(example.tokens, dtype="<i4")
            streams[key].update(json.dumps([name, LENGTH]).encode())
            streams[key].update(tokens[key])
            streams[key].update(segments)
            streams[key].update(np.ascontiguousarray(example.loss_weight, dtype="<f4"))
            exposure[key].add(example, anchors)
            if exposure[key].hits and _touches(tokens[key], selected, anchors):
                touched[key] += 1
        weight = exposure[ORIGINAL].active_weight - before
        total.weight += weight
        group.weight += weight
        _support(selected, documents, tokens, (total, group))
        cells[name].update(rows=1, events=len(selected.events), supervised_targets=PASSAGE * len(selected.events))

    if not total.weight or any(e.active_weight != total.weight for e in exposure.values()):
        raise ValueError("Empty or unmatched supervision")
    views = {}
    failures = []
    for key, e in exposure.items():
        views[key] = e.summary()
        del views[key]["overlap_hashes"]
        views[key].update(touched_rows=touched[key], added_overlap=len(e.hits - exposure[ORIGINAL].hits))
        if views[key]["added_overlap"] or touched[key]:
            failures.append(f"{key}_evaluation_anchor")
        if len(e.row_ids) < len(exposure[ORIGINAL].row_ids):
            failures.append(f"{key}_duplicate_rows_increased")

    result = total.summary()
    if not DOSE[0] <= result["dose"] <= DOSE[1]:
        failures.append("dose_outside_band")
    if result["clean_fraction"] < MIN_CLEAN:
        failures.append("insufficient_clean_fraction")
    summaries = {key: group.summary() for key, group in domains.items()}
    for key, summary in summaries.items():
        if summary["clean_spans"] < MIN_SPANS or summary["clean_fragments"] < MIN_FRAGMENTS:
            failures.append(f"insufficient_{key}_support")

    panel = hashlib.sha256()
    for span in sorted(anchors.spans):
        panel.update(span)
    identity = dict(
        recipe_sha256=digest(REPLAY_RECIPE),
        special_ids_sha256=digest(sorted(special_ids)),
        anchors_sha256=panel.hexdigest(),
        stream_sha256={key: stream.hexdigest() for key, stream in streams.items()},
    )
    return dict(
        **identity,
        fingerprint=digest(identity),
        anchors=len(anchors.spans),
        anchor_tokens=ANCHOR,
        cue_tokens=CUE,
        novel_prefix_tokens=NOVEL_PREFIX,
        exposure=views,
        total=result,
        domains=summaries,
        cells=dict(cells),
        limits=dict(dose=DOSE, clean_fraction=MIN_CLEAN, clean_spans=MIN_SPANS, clean_fragments=MIN_FRAGMENTS),
        failures=failures,
        passed=not failures,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=tuple(REPLAY_SEEDS), required=True)
    parser.add_argument("--corpus", nargs=7, required=True)
    args = parser.parse_args()
    if len(set(args.corpus)) != 7:
        raise ValueError("Expected seven distinct evaluation panels")
    configure_coreweave_s3()
    seed = REPLAY_SEEDS[args.size]
    origin = DIRECT_65K[args.size][1]
    with jax.default_device(jax.devices("cpu")[0]), redirect_stdout(io.StringIO()):
        config = materialized_config(_pilot(args.size, seed, "full"), PUBLISHED_PREFIX)
        if any(segment.value != BATCH for segment in config.trainer.trainer.batch_schedule.segments):
            raise ValueError("Expected 16 rows per optimizer update")
        tokenizer = config.data.the_tokenizer
        anchors = panel_anchors(tokenizer, args.corpus)
        if not anchors.spans:
            raise ValueError("Evaluation panels have no anchors")
        report = audit(_rows(config, seed, origin), anchors, tuple(tokenizer.all_special_ids))
    if report["total"]["rows"] != UPDATES * BATCH:
        raise ValueError("Expected 64 complete batches")
    report.update(size=args.size, origin=origin, updates=UPDATES, seed=seed, sample_version=SAMPLE.version)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
