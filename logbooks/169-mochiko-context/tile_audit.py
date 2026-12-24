# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CPU preflight of terminal tiles on 64 original direct 262K optimizer batches.

The audit reports aggregate counts and stream digests. It screens the selected
training rows against evaluation anchors after forming both rotations. A Q
start is a four-gram wholly inside Q whose nearest prior occurrence ends more
than 65,536 tokens before the start, excluding ongoing copies. Novel starts
also have a follower absent from all prior copies of that four-gram.
"""

import argparse
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from contextlib import redirect_stdout
from itertools import batched

import jax
import numpy as np
from levanter.data.text.examples import GrugLmExample
from marin.execution.lazy import materialized_config
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.grug.moe_hero_ep.ops.vibe_check.completions import digest

from .distant import PREFIX, DistantMatch, _document_pairs
from .pool_audit import ANCHOR, Anchors, Exposure, panel_anchors
from .repeat_audit import UPDATES, _pilot, _rows, _segments
from .repeat_pilots import ORIGINAL_SEED
from .tile import BATCH, BRIDGE, DISTRACTOR, LENGTH, PASSAGE, QUERY, RECIPE, TILE, Arm, Tile, plan, rotate
from .train import AGENT_CLUSTER, CODE_CLUSTERS, DIRECT_65K, PUBLISHED_PREFIX, SAMPLE

MIN_DOSE = 0.05
ORIGINAL = "original"
STREAMS = (ORIGINAL, Arm.FAR.value, Arm.NEAR.value)


def starts(tokens: np.ndarray, *, arm: Arm | None) -> Counter[str]:
    """Count isolated distant returns on the terminal Q with an observed follower."""
    # _document_pairs returns the last prefix index, reserving its next token.
    gap = DISTRACTOR + PREFIX - 1
    prior, current = _document_pairs(tokens, DistantMatch.PREFIX, gap)
    old, new = prior - PREFIX + 1, current - PREFIX + 1
    active = np.zeros(len(tokens), dtype=bool)
    active[new] = True
    keep = (new >= len(tokens) - QUERY) & ~active[new - 1]
    keep &= (old == 0) | (tokens[old - 1] != tokens[new - 1])
    if arm is not None:
        # A qualifying antecedent is in the first 64K. Exclude matches
        # crossing the first artificial join, including their follower.
        seam = PASSAGE if arm == Arm.FAR else DISTRACTOR
        keep &= (old >= seam) | (prior + 1 < seam)
    prior, current = prior[keep], current[keep]
    # Any earlier five-gram would contain this four-gram, and hence must
    # also be distant. Search across all occurrences, including older ones.
    _, copies = _document_pairs(tokens, DistantMatch.FULL, gap)
    novel = ~np.isin(current, copies)
    linked = (prior < PASSAGE) & (arm == Arm.FAR)
    return Counter(
        starts=len(current),
        novel=int(novel.sum()),
        from_p=int(linked.sum()),
        novel_from_p=int((linked & novel).sum()),
    )


def _check(rows: Sequence[GrugLmExample], tile: Tile, donor: Tile, far: GrugLmExample, near: GrugLmExample) -> int:
    """Check full role-aligned sequences, next-token weights, and boundaries independently."""
    source = rows[tile.slot]
    original = np.asarray(source.tokens)
    a, b = tile.start, tile.start + TILE
    q, z = b - QUERY, b - QUERY - BRIDGE
    d = np.asarray(rows[donor.slot].tokens)[donor.start : donor.start + DISTRACTOR]
    p = original[z - PASSAGE : z]
    before = _segments(source)
    ids = _segments(far)
    boundaries = before[:-1] != before[1:]
    if a:
        boundaries[a - 1] = True
    first = np.r_[True, boundaries] & (ids >= 0)
    if (
        not np.array_equal(ids, _segments(near))
        or not np.array_equal(before < 0, ids < 0)
        or not np.array_equal(ids[:-1] != ids[1:], boundaries)
        or np.any(np.diff(ids[first]) <= 0)
        or not np.all(ids[a:b] == ids[a])
        or ids[a] < 0
        or (b < LENGTH and ids[b - 1] == ids[b])
    ):
        raise ValueError("Tile isolation or packed document boundaries changed")

    weights = np.asarray(far.loss_weight)
    initial = np.asarray(source.loss_weight)
    if (
        not np.array_equal(weights, near.loss_weight)
        or weights.sum(dtype=np.float64) != initial.sum(dtype=np.float64)
        or np.any(weights < 0)
        or not np.array_equal(weights[q - 1 : b - 1], initial[q - 1 : b - 1])
        or not np.all(weights[q - 1 : b - 1] == 1)
        or not np.array_equal(weights[: max(0, a - 1)], initial[: max(0, a - 1)])
        or not np.array_equal(weights[b:], initial[b:])
    ):
        raise ValueError("Changed paired loss mass or Q targets")
    # Every jump is masked. The enabled labels and their weights then
    # follow directly from the equality of each piece and its weights.
    seams = [a + DISTRACTOR, a + PASSAGE, z, b] + ([a] if a else [])
    if (
        np.any(weights[np.asarray(seams) - 1])
        or not np.array_equal(weights[a : a + PASSAGE], weights[a + DISTRACTOR : z])
        or not np.array_equal(weights[a : a + DISTRACTOR], weights[a + PASSAGE : z])
        or weights[a : a + DISTRACTOR].sum() != DISTRACTOR
        or weights[a : a + PASSAGE].sum() != PASSAGE
    ):
        raise ValueError("Unmasked tile join or unequal weighted target identities")
    for edited, left, right in ((far, p, d), (near, d, p)):
        tokens = np.asarray(edited.tokens)
        mid = a + len(left)
        if (
            not np.array_equal(tokens[:a], original[:a])
            or not np.array_equal(tokens[a:mid], left)
            or not np.array_equal(tokens[mid:z], right)
            or not np.array_equal(tokens[z:], original[z:])
        ):
            raise ValueError("Changed tile content, true bridge, Q or packed neighbors")
    return int(np.count_nonzero((initial > 0) & (weights == 0)))


def _domain(name: str) -> str:
    if not re.fullmatch(r"c\d{2}q[0-4](/(long|short))?", name):
        raise ValueError("Expected a Harrier cell")
    cluster = name[:3]
    return "code" if cluster in CODE_CLUSTERS else "agent" if cluster == AGENT_CLUSTER else "other"


def _summary(counts: Counter) -> dict:
    summary: dict[str, float | None] = dict(counts)
    summary["candidate_fraction"] = counts["candidates"] / counts["rows"]
    summary["retained_fraction"] = counts["selected"] / counts["rows"]
    summary["q_fraction"] = counts["q_weight"] / counts["weight"] if counts["weight"] else 0
    for label in ("starts", "novel"):
        near = counts[f"near_{label}"]
        far = counts[f"far_{label}"]
        summary[f"far_minus_near_{label}"] = far - near
        summary[f"far_over_near_{label}"] = far / near if near else None
    return summary


def audit(rows: Iterable[tuple[str, GrugLmExample]], anchors: Anchors) -> dict:
    """Validate one complete stream without materializing prompts or exporting row identities."""
    exposure = {key: Exposure() for key in STREAMS}
    stream = {key: hashlib.sha256() for key in STREAMS}
    queries: set[bytes] = set()
    domains: dict[str, Counter] = defaultdict(Counter)
    total = Counter()
    update_sizes = Counter()
    for update, batch in enumerate(batched(rows, BATCH)):
        names, examples = zip(*batch, strict=True)
        selected = plan(names, examples, update=update)
        eligible = {tile.slot for tile in selected.candidates}
        pairs = {t.slot: (t, d) for t, d in selected.pairs}
        if (
            len(pairs) != len(selected.pairs)
            or {t for t, _ in selected.pairs} != {d for _, d in selected.pairs}
            or any(names[t.slot].split("/")[0] == names[d.slot].split("/")[0] for t, d in selected.pairs)
        ):
            raise ValueError("Expected a bijective exchange between distinct cells")
        update_sizes[len(pairs)] += 1
        for slot, (name, row) in enumerate(batch):
            weights = np.asarray(row.loss_weight)
            if not np.isfinite(weights).all() or (weights < 0).any():
                raise ValueError("Invalid training weight")
            counts = Counter(
                rows=1,
                candidates=int(slot in eligible),
                selected=int(slot in pairs),
                weight=float(weights.sum(dtype=np.float64)),
                q_weight=0,
            )
            far = near = row
            if slot in pairs:
                tile, donor = pairs[slot]
                far, near = (rotate(examples, tile, donor, arm=arm) for arm in (Arm.FAR, Arm.NEAR))
                counts["masked_predictors"] = _check(examples, tile, donor, far, near)
                counts["q_weight"] = QUERY
                end = tile.start + TILE
                query = np.asarray(row.tokens)[end - QUERY : end]
                queries.add(hashlib.blake2b(query, digest_size=16).digest())
                # Compare with all originally visible history of the same Q.
                original_ids = _segments(row)
                doc_start = int(np.flatnonzero(original_ids == original_ids[tile.start])[0])
                for key, example, start in (
                    (ORIGINAL, row, doc_start),
                    (Arm.FAR, far, tile.start),
                    (Arm.NEAR, near, tile.start),
                ):
                    evidence = starts(np.asarray(example.tokens)[start:end], arm=None if key == ORIGINAL else Arm(key))
                    counts.update({f"{key}_{k}": v for k, v in evidence.items()})

            for key, example in ((ORIGINAL, row), (Arm.FAR, far), (Arm.NEAR, near)):
                # Same ordered fingerprint as repeat_audit on the original stream.
                stream[key].update(json.dumps([name, LENGTH]).encode())
                stream[key].update(np.ascontiguousarray(example.tokens, dtype="<i4"))
                stream[key].update(_segments(example))
                stream[key].update(np.ascontiguousarray(example.loss_weight, dtype="<f4"))
                exposure[key].add(example, anchors)
            domains[_domain(name)].update(counts)
            total.update(counts)

    if not total["weight"] or not all(e.active_weight for e in exposure.values()):
        raise ValueError("No active training rows")
    summaries = {}
    for key, item in exposure.items():
        view = item.summary()
        del view["overlap_hashes"]
        view.update(overlap=len(item.hits), active_weight=item.active_weight)
        summaries[key] = view
    result = _summary(total)
    failures = []
    if result["q_fraction"] < MIN_DOSE:
        failures.append("insufficient_q_weight")
    if any(item.hits for item in exposure.values()):
        failures.append("evaluation_anchor_overlap")
    if any(view["repeated_rows"] for view in summaries.values()):
        failures.append("duplicate_rows")
    if len(queries) != total["selected"]:
        failures.append("duplicate_queries")
    for measure in ("starts", "novel"):
        if result[f"far_minus_near_{measure}"] <= 0:
            failures.append(f"no_{measure}_enrichment")
    for domain in ("code", "other"):
        if not domains.get(domain, Counter())["far_novel_from_p"]:
            failures.append(f"no_{domain}_novel_from_p")
    panel = hashlib.sha256()
    for span in sorted(anchors.spans):
        panel.update(span)
    identity = dict(
        recipe_sha256=digest(RECIPE),
        anchors_sha256=panel.hexdigest(),
        stream_sha256={key: h.hexdigest() for key, h in stream.items()},
    )
    return dict(
        **identity,
        fingerprint=digest(identity),
        anchors=len(anchors.spans),
        anchor_tokens=ANCHOR,
        exposure=summaries,
        total=result,
        domains={key: _summary(group) for key, group in sorted(domains.items())},
        selected_per_update=update_sizes,
        minimum_q_fraction=MIN_DOSE,
        failures=failures,
        passed=not failures,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("d1536", "d2048"), required=True)
    parser.add_argument("--corpus", nargs="+", required=True)
    args = parser.parse_args()
    configure_coreweave_s3()
    origin = DIRECT_65K[args.size][1]
    with jax.default_device(jax.devices("cpu")[0]), redirect_stdout(io.StringIO()):
        config = materialized_config(_pilot(args.size, ORIGINAL_SEED, "full"), PUBLISHED_PREFIX)
        schedule = config.trainer.trainer.batch_schedule
        if any(segment.value != BATCH for segment in schedule.segments):
            raise ValueError("Expected 16 rows per optimizer update")
        anchors = panel_anchors(config.data.the_tokenizer, args.corpus)
        if not anchors.spans:
            raise ValueError("Evaluation panels have no anchors")
        report = audit(_rows(config, ORIGINAL_SEED, origin), anchors)
    if report["total"]["rows"] != UPDATES * BATCH:
        raise ValueError("Expected 64 complete batches")
    report.update(size=args.size, origin=origin, updates=UPDATES, seed=ORIGINAL_SEED, sample_version=SAMPLE.version)
    print(json.dumps(report, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
