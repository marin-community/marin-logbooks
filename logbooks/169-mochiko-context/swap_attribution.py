# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Decompose D2048 and Qwen G64 on paired, tokenizer-specific prefix rotations.

    uv run python -m logbooks.169-mochiko-context.swap_attribution \
        --panel cross --target 512 --sensitivity

Short is 64K. Benefit = swapped - full, distractor_cost = swapped - short,
and gain = benefit - distractor_cost. Differences subtract the second model.
Contributions divide by ALL target bytes within source. Book_code weights
sources equally. Intervals resample whole donor blocks jointly across models,
caps and labels. The sensitivity retains only pairs with at most 4096 extra
shared bytes on both sides for both tokenizers.

Each segment ends on a shared target token boundary. Span labels use any
16-byte target phrase covering its last byte with a match visible before
the segment. These labels can use future target bytes. Prefix labels use
only the previous 16 bytes and a prior occurrence with a visible successor.
Recent matches take precedence and include preceding teacher-forced segments.
Both labelings use original history. Distant matches can survive in a retained
bridge or occur in the donor. The categories locate changes in likelihood,
without establishing that any particular occurrence caused a prediction.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, Key, _estimate
from .attribution import _span_ends, token_ends, token_rows, tokenizer_for
from .chunk_effect import panel_paths
from .corpus import Example
from .direct_262 import DIRECT_END, LONG_TARGETS
from .direct_transfer import Panel
from .exchange_gap import BRIDGE_LIMIT, Block, _check_models, _draws, _metrics, _read
from .matched_continuation import DIRECT_65K
from .matched_exposure import INHERITED
from .mean_262 import WINDOWS
from .prefix_swap import Model, _bridges, paired_blocks, verified_scores
from .repeat_262 import GROUPS, PANELS, _checkpoint
from .temporal_mean import _source_paths

N = 16
TARGETS = LONG_TARGETS[1:]
CAPS = ("64k", "full", "swapped")
ARMS = ("parent", "mean", "qwen")
CATEGORIES = ("other", "recent", "distant_only")
LABELS = ("span", "prefix")
type Losses = dict[Key, np.ndarray]


@dataclass(frozen=True)
class Contribution:
    byte_share: Estimate
    parent: dict[str, Estimate]
    mean: dict[str, Estimate]
    qwen: dict[str, Estimate]
    mean_minus_parent: dict[str, Estimate]
    qwen_minus_mean: dict[str, Estimate]


@dataclass(frozen=True)
class Summary:
    documents: int
    blocks: int
    target_bytes: int
    max_bridge_bytes: dict[str, int]
    contributions: dict[str, Contribution]


def _labels(ex: Example, starts: np.ndarray, stops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    full, short = (ex.prompts[c].encode() for c in ("full", "64k"))
    if not full.endswith(short) or not 0 < len(short) < len(full):
        raise ValueError("Expected an exact 64K suffix")
    text = full + ex.target.encode()
    visible = len(full) + starts
    recent = len(full) - len(short)
    found, local = _span_ends(text, len(full), recent, N)[:, stops - 1] <= visible
    span = np.where(local, 1, np.where(found, 2, 0))
    # Search up to (but excluding) the last visible byte so a successor is already known.
    prior = np.array([text.rfind(text[end - N : end], 0, end - 1) if end >= N else -1 for end in visible.tolist()])
    prefix = np.where(prior >= recent, 1, np.where(prior >= 0, 2, 0))
    return span, prefix


def _document(ex: Example, tokenizers: tuple, losses: list[Losses]) -> np.ndarray:
    """Group segment bytes and nine native bit totals by each independent labeling."""
    marin, qwen = (token_ends(tok, ex.target) for tok in tokenizers)
    stops = np.intersect1d(marin, qwen, assume_unique=True)
    starts = np.r_[0, stops[:-1]]
    fields = [stops - starts]
    for ends, rows in zip((marin, marin, qwen), losses, strict=True):
        first = np.searchsorted(ends, starts, side="right")
        for cap in CAPS:
            bits = rows[ex.source, ex.uid, cap]
            if len(bits) != len(ends):
                raise ValueError(f"Tokenization differs from scores for {ex.source}/{ex.uid}")
            fields.append(np.add.reduceat(bits, first))
    return np.array(
        [
            [np.bincount(labels, weights=x, minlength=len(CATEGORIES)) for x in fields]
            for labels in _labels(ex, starts, stops)
        ]
    )


def _paths(root: Path, tag: str, target: int) -> list[tuple[Path, Path]]:
    names = ("d2048-65dir", f"d2048-262x16dirmean-u{target}", "q2b")
    return [
        (root / f"cg169-{'cond' if n != 'q2b' else ''}{tag}-{n}-tok.jsonl", root / f"cg169-s64{tag}-{n}-tok.jsonl")
        for n in names
    ]


def _blocks(root: Path, tag: str, panel: Panel, target: int, models: dict[str, Model], tokenizers: tuple) -> list[Block]:
    source = PANELS[tag][0]
    base = panel.corpus.parent / f"m169-{tag}"
    plan = Path(f"{base}-pairs64.json")
    marin = _read(Path(f"{base}-m64-marin.jsonl.gz"))
    qwen = _read(Path(f"{base}-m64-qwen.jsonl.gz"))
    scores, losses = [], []
    for arm, (orig, swap) in zip(ARMS, _paths(root, tag, target), strict=True):
        digest, examples = qwen if arm == "qwen" else marin
        data = verified_scores(examples, digest, orig, swap, "64k")
        model = data.model
        if examples[0].source != source or data.original_hash != panel.sha256:
            raise ValueError(f"Wrong domain or original panel in {orig}")
        if model != models.setdefault(arm, model) or json.loads(model.overrides):
            raise ValueError(f"Different model or attention override in {orig}")
        expected_attention = ("qwen", None, None, None, None, 0.0, 0.0, None) if arm == "qwen" else INHERITED
        if model.attention != expected_attention:
            raise ValueError(f"Wrong attention in {orig}")
        scores.append(data)
        original, swapped = token_rows(orig), token_rows(swap)
        if any(k[2] == "swapped" for k in original) or any(k[2] != "swapped" for k in swapped):
            raise ValueError("Unexpected exchanged conditions")
        losses.append(original | swapped)

    _check_models(scores[0], scores[1], "64k", native_pair=True)
    _check_models(scores[1], scores[2], "64k", native_pair=False)
    parent, start = DIRECT_65K["d2048"]
    steps = [start + t for t in WINDOWS["d2048", target]]
    expected = _source_paths(_checkpoint(f"grug/{DIRECT_END}", steps[-1]), steps)
    if (
        models["parent"].checkpoint != _checkpoint(parent, start)
        or tuple(s.path for s in models["mean"].endpoints) != expected
    ):
        raise ValueError("Expected the D2048 direct 65K handoff and requested four-save mean")

    left = paired_blocks(marin[1], "64k", plan, scores[:2])
    right = paired_blocks(qwen[1], "64k", plan, scores[2:])
    units = []
    for a, b in zip(left, right, strict=True):
        for x, y in zip(a, b, strict=True):
            if x.uid != y.uid or x.target != y.target or any(x.prompts[c] != y.prompts[c] for c in CAPS[:2]):
                raise ValueError("Different original targets or prompts across tokenizers")
        bridges = _bridges(a, "64k"), _bridges(b, "64k")
        size = sum(len(ex.target.encode()) for ex in a)
        totals = [size, *(sum(s.bits[source, ex.uid, c] for ex in a) for s in scores for c in CAPS)]
        parts = np.sum([_document(ex, tokenizers, losses) for ex in a], axis=0)
        if not np.allclose(parts.sum(axis=-1), totals, rtol=1e-12, atol=1e-12):
            raise ValueError("Contributions failed to recover the aggregate byte or loss totals")
        units.append(Block(len(a), size, bridges, parts))
    return units


def _contribution(values: np.ndarray) -> Contribution:
    share = _estimate(values[:, 0])
    parent, mean, qwen = np.split(values[:, 1:], 3, axis=1)
    return Contribution(share, *map(_metrics, (parent, mean, qwen, mean - parent, qwen - mean)))


def _summarize(data: dict[str, list[Block]], limit: int | None) -> dict[str, Summary]:
    groups = {
        source: [b for b in units if limit is None or (b.documents == 2 and max(b.max_bridge_bytes) <= limit)]
        for source, units in data.items()
    }
    draws = {s: _draws(s, blocks).reshape(-1, *blocks[0].bits.shape) for s, blocks in groups.items() if blocks}
    if len(draws) == 2:
        draws["book_code"] = (draws["book"] + draws["code"]) / 2
        groups["book_code"] = groups["book"] + groups["code"]
    result = {}
    for source, units in groups.items():
        parts, maxima = {}, {}
        if units:
            samples = draws[source]
            parts["total"] = _contribution(samples[:, 0].sum(axis=-1))
            for i, label in enumerate(LABELS):
                for j, category in enumerate(CATEGORIES):
                    parts[f"{label}_{category}"] = _contribution(samples[:, i, :, j])
            maxima = {name: max(b.max_bridge_bytes[i] for b in units) for i, name in enumerate(("marin", "qwen"))}
        result[source] = Summary(
            sum(b.documents for b in units), len(units), sum(b.target_bytes for b in units), maxima, parts
        )
    return result


def compare(root: Path, panels: dict[str, Panel], target: int, tokenizers: tuple, *, sensitivity: bool = False) -> dict:
    """Compare native losses from three models on the same paired exchanges."""
    if target not in TARGETS or set(panels) not in (set(GROUPS["cross"]), set(GROUPS["fresh"])):
        raise ValueError("Supply cross or fresh panels and a registered direct D2048 endpoint")
    models = {}
    data = {PANELS[tag][0]: _blocks(root, tag, panel, target, models, tokenizers) for tag, panel in panels.items()}
    result = dict(
        target=target,
        ngram_bytes=N,
        checkpoints={key: model.checkpoint for key, model in models.items()},
        panels={tag: panel.sha256 for tag, panel in panels.items()},
        primary=_summarize(data, None),
    )
    if sensitivity:
        result["pairs_4096"] = _summarize(data, BRIDGE_LIMIT)
    return result


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/tmp"))
    parser.add_argument("--panel", choices=("cross", "fresh"), required=True)
    parser.add_argument("--target", type=int, choices=TARGETS, default=512)
    parser.add_argument(
        "--sensitivity", action="store_true", help="Also report complete pairs through 4096 bridge bytes"
    )
    args = parser.parse_args(argv)
    panels = panel_paths(args.corpus_dir, args.panel)
    files = _paths(args.root, next(iter(panels)), args.target)
    tokenizers = tokenizer_for(files[0][0]), tokenizer_for(files[2][0])
    report = compare(args.root, panels, args.target, tokenizers, sensitivity=args.sensitivity)
    expected = {"book": 96, "code": 63 if args.panel == "cross" else 96}
    if any(report["primary"][source].documents != n for source, n in expected.items()):
        raise ValueError(f"Expected {expected} documents for {args.panel}")
    print(json.dumps(report, default=asdict, allow_nan=False))


if __name__ == "__main__":
    main()
