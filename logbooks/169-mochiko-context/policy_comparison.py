# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare frozen 65K policies on the same documents across two checkpoints.

Use --panel CORPUS STANDARD JOINT [QWEN] once per disjoint group of domains.
STANDARD and JOINT are positional labels for reference and candidate. They
can be different budgets of the same recipe, for example 128 and 1024.
Use --identities with the same panels to audit the ordered score paths,
checkpoints and attention settings as JSON lines before scoring. A null qk
means the stage default. This mode checks model metadata only.

Both Mochiko scores must include conditional token losses at 4K, 16K, 32K and
full with history guard zero and similarity scale 16. Optional Qwen scores use
measure --token-losses at those caps. The ensemble pairs 4K with each longer
view independently on each model's own tokens. G4 and G16 subtract full BPB
from the respective shorter BPB. A null reference gives levels. Differences
are candidate minus reference, so lower loss and higher gain favor the candidate.

With --joint-newton 64 or 256, use prompt_newton scores for JOINT. Compare
each fitted view alone (joint_newton_bias) and the causal pair of fitted 4K
and longer views (joint_newton) at the same ridge and prior on every panel.

Pool bytes within domains and average book and code equally. Paired 95%
intervals resample documents, conditioning on the checkpoints. Qwen contrasts
also take absolute G4 gaps after pooling each draw. Negative distance changes
mean closer to Qwen. Percentile intervals near a zero gap are descriptive.
"""

import argparse
import json
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import newton_scores
from .analysis import (
    ATTENTION_FIELDS,
    NATURAL,
    RESAMPLES,
    SEED,
    Estimate,
    Key,
    Score,
    _check_corpus,
    _check_match,
    _draws,
    _estimate,
    _select,
    attention_settings,
    read_scores,
)
from .conditional_ensemble import BLENDS, _interval, _token_losses, _variants
from .conditional_report import ARMS, TEMPERATURE
from .corpus import TOKENIZER_REVISION
from .history_ensemble import _losses
from .residual_report import CAPS

type Panel = tuple[Path, Path, Path] | tuple[Path, Path, Path, Path]
BLEND = {ARMS[name][0]: name for name in BLENDS}
POLICIES = ("native", "bias", "ensemble", "both")
NAMES = tuple(f"{recipe}_{policy}" for recipe in ("standard", "joint") for policy in POLICIES)
NEWTON = ("joint_newton", "joint_newton_bias")
COMPARISONS = (
    *((name, None) for name in NAMES),
    *((name, "standard_native") for name in NAMES[1:]),
    *((f"joint_{policy}", f"standard_{policy}") for policy in POLICIES[1:]),
    ("joint_both", "joint_native"),
)
QWEN = ("qwen_native", "qwen_two")
QWEN_COMPARISONS = (
    *((name, None) for name in QWEN),
    ("standard_native", "qwen_native"),
    ("joint_native", "qwen_native"),
    ("joint_both", "qwen_native"),
    ("joint_both", "qwen_two"),
    ("joint_ensemble", "qwen_two"),
)


@dataclass(frozen=True)
class Distance:
    """Compare to the same Qwen policy, and to the original pair of native models."""

    absolute: Estimate
    change_vs_standard_native: Estimate
    change_vs_joint_native: Estimate
    change_vs_native_pair: Estimate


@dataclass(frozen=True)
class Result:
    source: str
    n_docs: int
    size: str
    coefficient: float
    candidate: str
    reference: str | None
    bpb_4k: Estimate
    bpb_16k: Estimate
    bpb_32k: Estimate
    bpb_full: Estimate
    g4: Estimate
    g16: Estimate
    g4_distance: Distance | None = None
    ridge: int | None = None


def _identity(path: Path, expected_stage: str = "ctx65k") -> tuple:
    with path.open() as rows:
        identities = {
            (r.get("size"), r.get("checkpoint"), r.get("tokenizer_revision"), *attention_settings(r))
            for r in map(json.loads, rows)
        }
    if len(identities) != 1:
        raise ValueError(f"Mixed model or tokenizer in {path}")
    (identity,) = identities
    size, checkpoint, revision, stage, *_ = identity
    if expected_stage == "qwen":
        # measure records the shared Qwen tokenizer and model revision in the checkpoint.
        repo, _, sha = (checkpoint or "").partition("@")
        pinned = repo == f"Qwen/Qwen3.5-{size}-Base" and re.fullmatch("[0-9a-f]{40}", sha) and revision in (None, sha)
    else:
        pinned = revision == TOKENIZER_REVISION
    if not size or not checkpoint or stage != expected_stage or not pinned:
        raise ValueError(f"Expected a {expected_stage} checkpoint and pinned tokenizer in {path}")
    return identity


def _policies(path: Path, base: dict[Key, Score], coefficient: float, *, joint_newton: int | None = None):
    arm = BLEND[coefficient]
    extra = []
    if joint_newton is None:
        native, corrected = _token_losses(path, base, guard=0, temperature=TEMPERATURE)
        fixed = corrected[arm]
    else:
        native, fixed, fitted, _ = newton_scores._read(path, base, coefficient)
        losses = fitted[joint_newton]
        extra = [
            newton_scores._policy(base, losses),
            {key: replace(row, bits=float(losses[key].sum())) for key, row in base.items()},
        ]
    variants = _variants(base, native, {arm: fixed})
    return [variants[method, coefficient if method in ("bias", "both") else 0.0] for method in POLICIES] + extra


def _qwen_policies(path: Path, standard: dict[Key, Score]):
    base = _select(path, CAPS, None)
    # Token counts may differ. Match the full set of documents and exact UTF-8 inputs.
    _check_match(standard, base)
    try:
        losses = _losses(path, base)
    except KeyError as error:
        raise ValueError("Qwen scores require --token-losses") from error
    variants = _variants(base, losses, {})
    return [variants[method, 0.0] for method in ("native", "ensemble")]


def _samples(source: str, files: list[dict[Key, Score]]) -> tuple[int, np.ndarray]:
    base = files[0]
    docs = sorted(uid for src, uid, cap in base if src == source and cap == "full")
    views = {}
    for cap in CAPS:
        if any((source, uid, cap) not in base for uid in docs):
            raise ValueError(f"Missing {cap} view for {source}")
        # Sorting and seeding by domain reproduces the same draw for every cap.
        rows = [base[source, uid, cap] for uid in docs]
        paired = _draws(rows, files, RESAMPLES, SEED)["micro"]
        views[cap], views["full"] = paired[:, ::2], paired[:, 1::2]
    full = views["full"]
    metrics = [views[cap] for cap in CAPS] + [full, views["4k"] - full, views["16k"] - full]
    return len(docs), np.stack(metrics, axis=-1)


def _distance(gains: dict[str, np.ndarray], candidate: str, reference: str) -> Distance:
    gap = np.abs(gains[candidate] - gains[reference])
    return Distance(
        _estimate(gap),
        _estimate(gap - np.abs(gains["standard_native"] - gains[reference])),
        _estimate(gap - np.abs(gains["joint_native"] - gains[reference])),
        _estimate(gap - np.abs(gains["standard_native"] - gains["qwen_native"])),
    )


def _ordered_models(panels: list[Panel]) -> tuple[tuple, ...]:
    if {len(panel) for panel in panels} not in ({3}, {4}):
        raise ValueError("Supply CORPUS STANDARD JOINT and optionally QWEN on every panel")
    identities = None
    for _, standard, joint, *qwen in panels:
        group = _identity(standard), _identity(joint), *(_identity(path, "qwen") for path in qwen)
        if group[0][0] != group[1][0] or (identities is not None and group != identities):
            raise ValueError("Different model sizes or inconsistent ordered checkpoints across panels")
        identities = group
    assert identities is not None
    return identities


def compare(panels: list[Panel], coefficient: float, *, joint_newton: int | None = None) -> list[Result]:
    """Return paired policy levels and differences, optionally adding the JOINT prompt fits."""
    if coefficient not in BLEND:
        raise ValueError("Choose coefficient 0.125 or 0.25")
    if joint_newton is not None and joint_newton not in newton_scores.RIDGES:
        raise ValueError(f"Choose a Newton ridge from {newton_scores.RIDGES}")
    identities = _ordered_models(panels)
    with_qwen = len(panels[0]) == 4
    names = NAMES
    comparisons = COMPARISONS + QWEN_COMPARISONS if with_qwen else COMPARISONS
    if joint_newton is not None:
        names += NEWTON
        references = (None, "standard_native", "joint_native", "joint_both") + (QWEN if with_qwen else ())
        comparisons += tuple((name, ref) for name in NEWTON for ref in references)
    if with_qwen:
        names += QWEN
    samples = {}
    for corpus, standard, joint, *qwen in panels:
        a, b = read_scores(standard), read_scores(joint)
        _check_match(a, b)
        if any(row.n_tokens != b[key].n_tokens for key, row in a.items()):
            raise ValueError("Different target token counts")
        sources = {row.source for row in a.values()}
        if not sources <= set(NATURAL) or sources.intersection(samples):
            raise ValueError("Expected disjoint natural domains across panels")
        _check_corpus(corpus, a, CAPS, sorted(sources), 0)
        files = _policies(standard, a, coefficient) + _policies(joint, b, coefficient, joint_newton=joint_newton)
        if qwen:
            files.extend(_qwen_policies(qwen[0], a))
        for source in sorted(sources):
            samples[source] = _samples(source, files)

    if "book" in samples and "code" in samples:
        (n, book), (m, code) = samples["book"], samples["code"]
        samples["book_code"] = n + m, (book + code) / 2

    results = []
    for source, (count, matrix) in samples.items():
        values = dict(zip(names, matrix.transpose(1, 2, 0), strict=True))
        gains = {name: row[4] for name, row in values.items()}
        for candidate, reference in comparisons:
            metrics = values[candidate] if reference is None else values[candidate] - values[reference]
            size = identities[2][0] if candidate in QWEN else identities[0][0]
            distance = _distance(gains, candidate, reference) if reference in QWEN else None
            results.append(
                Result(
                    source,
                    count,
                    size,
                    coefficient,
                    candidate,
                    reference,
                    *map(_estimate, metrics),
                    g4_distance=distance,
                    ridge=joint_newton if candidate in NEWTON else None,
                )
            )
    return results


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, nargs="+", action="append", required=True, metavar="PATH")
    parser.add_argument("--coefficient", type=float, choices=tuple(BLEND))
    parser.add_argument("--joint-newton", type=int, choices=newton_scores.RIDGES, help="Use prompt_newton for JOINT")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--compact", action="store_true")
    output.add_argument("--identities", action="store_true", help="Print ordered checkpoint metadata only")
    args = parser.parse_args(argv)
    if args.identities:
        models = _ordered_models(args.panel)
        fields = (
            "size",
            "checkpoint",
            "tokenizer_revision",
            *ATTENTION_FIELDS,
            "depth_ramp",
            "uniform_ramp",
            "adapter_sha256",
        )
        roles = ("standard", "joint", "qwen")[: len(models)]
        for corpus, *paths in args.panel:
            for role, path, model in zip(roles, paths, models, strict=True):
                row = dict(corpus=str(corpus), role=role, scores=str(path), **dict(zip(fields, model, strict=True)))
                if role == "qwen":
                    row["tokenizer_revision"] = row["checkpoint"].split("@")[1]
                print(json.dumps(row, allow_nan=False))
        return
    if args.coefficient is None:
        parser.error("--coefficient is required for policy comparison")
    results = compare(args.panel, args.coefficient, joint_newton=args.joint_newton)
    if args.compact:
        print("source n size coefficient candidate minus reference | BPB 4K | 16K | 32K | full | G4 | G16 (95% CI)")
        if len(args.panel[0]) == 4:
            print("Qwen contrasts append absolute G4 gap | change vs standard_native | vs joint_native | vs native pair")
    for row in results:
        if args.compact:
            label = row.candidate if row.reference is None else f"{row.candidate} - {row.reference}"
            if row.ridge is not None:
                label += f" (ridge {row.ridge})"
            values = [row.bpb_4k, row.bpb_16k, row.bpb_32k, row.bpb_full, row.g4, row.g16]
            if gap := row.g4_distance:
                values.extend(
                    [gap.absolute, gap.change_vs_standard_native, gap.change_vs_joint_native, gap.change_vs_native_pair]
                )
            print(
                f"{row.source} {row.n_docs} {row.size} {row.coefficient:g} {label}", *map(_interval, values), sep=" | "
            )
        else:
            record = asdict(row)
            if row.ridge is None:
                del record["ridge"]
            print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
