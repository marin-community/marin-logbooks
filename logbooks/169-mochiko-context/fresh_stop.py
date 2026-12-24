# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Replicate d2048 stopping comparisons on 96 additional books and 96 repositories.

    uv run python -m logbooks.169-mochiko-context.fresh_stop \
        --root scratch/scores --books /tmp/m169-newbooks65-v1.jsonl.gz \
        --code /tmp/m169-fresh65-v1.jsonl.gz --through both --qwen

Use native token losses from the conditional scorer. Raw evaluates the three
individual stops. Early adds the 5120 weight mean, both also adds the 6144
mean. Changes are candidate minus reference in BPB. Each stop allows .0005
higher 4K and full BPB and .0005 lower G4. Optional Qwen comparisons use
the same documents and draws, without a stopping decision or token ratio.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import RESAMPLES, SEED, Estimate, _check_corpus, _check_match, _draws, read_scores
from .budget_decision import SIGNS, TOLERANCE
from .conditional_ensemble import _token_losses
from .conditional_report import TEMPERATURE
from .corpus import TOKENIZER_REVISION
from .direct_transfer import ATTENTION, Panel
from .history_ensemble import _losses
from .horizon import _handoff
from .long_transfer import EXTENSIONS
from .mean_stop import EARLY, LAST, THROUGH, Comparison
from .mean_transfer import WINDOWS, _mean_id
from .mrcr_replication import QWEN, QWEN_REVISION
from .odds_transfer import _estimates
from .policy_comparison import _identity
from .residual_report import CAPS
from .train import D2048_65K_VERSION, PUBLISHED_PREFIX

BOOKS_HASH = "826322026ede187f189984e420d0a09cf42253c8af73b49670c66a76ac9af7dd"
CODE_HASH = "7ebabde074f5e2570af09c6dce996212de6e7ccd0b8b1feb24e9a434b0fe603f"
PANEL = "new192"
type Model = tuple[int, str]


@dataclass(frozen=True)
class QwenComparison:
    panel: str
    domain: str
    stop: int
    candidate: str
    reference: str
    delta: dict[str, Estimate]


def _checkpoint(step: int) -> str:
    start = _handoff("d2048", "ctx16k")
    return f"{PUBLISHED_PREFIX}/grug/{EXTENSIONS['d2048']}/{D2048_65K_VERSION}/checkpoints/step-{start + step}"


def _read(
    root: Path, panel: Panel, source: str, models: list[Model], identities: dict[int, str], qwen: bool
) -> np.ndarray:
    tag = "newbooks65" if source == "book" else "fresh65"
    files = []
    for step, kind in models:
        suffix = "mean" if kind == "mean" else ""
        path = root / f"cg169-cond{tag}-d2048-65x16gd4k{suffix}-u{step}-tok.jsonl"
        checkpoint = _checkpoint(step)
        if kind == "mean":
            checkpoint = _mean_id(path, [_checkpoint(t) for t in WINDOWS["d2048", step]])
            if identities.setdefault(step, checkpoint) != checkpoint:
                raise ValueError("Changed temporal mean across panels")
        if _identity(path) != ("d2048", checkpoint, TOKENIZER_REVISION, *ATTENTION):
            raise ValueError(f"Unexpected direct checkpoint or attention in {path}")
        scores = read_scores(path)
        if not files:
            if next(iter(scores.values())).dataset_hash != panel.sha256:
                raise ValueError(f"Unexpected corpus digest in {path}")
            _check_corpus(panel.corpus, scores, CAPS, [source], 0)
        else:
            _check_match(files[0], scores)
            if any(r.n_tokens != files[0][k].n_tokens for k, r in scores.items()):
                raise ValueError(f"Changed target token counts in {path}")
        _token_losses(path, scores, guard=0, temperature=TEMPERATURE)
        files.append(scores)

    if qwen:
        path = root / f"cg169-{tag}-q2b-tok.jsonl"
        if _identity(path, "qwen")[:2] != ("2B", f"{QWEN}@{QWEN_REVISION}"):
            raise ValueError(f"Unexpected Qwen checkpoint in {path}")
        reference = read_scores(path)
        _check_match(files[0], reference)
        _losses(path, reference)
        files.append(reference)

    # Match mean_stop's replication seed and fixed reduction shape for every model.
    rows = [r for (_, _, cap), r in sorted(files[0].items()) if cap == "4k"]
    curves = []
    for scores in files:
        short, full = _draws(rows, [scores], RESAMPLES, SEED + 1)["micro"].T
        curves.append(np.stack([short, full, short - full], axis=-1))
    return np.stack(curves)


def evaluate(
    root: Path, books: Panel, code: Panel, *, through: str = "raw", qwen: bool = False
) -> Iterator[Comparison | QwenComparison]:
    """Pair native comparisons by document and combine source BPB with equal weights."""
    if through not in THROUGH:
        raise ValueError(f"Expected one of {THROUGH}")
    comparisons = [(step, "raw", "raw") for step in (4608, 5120, 5632)]
    if through != "raw":
        comparisons.append((EARLY[1], "mean", "raw"))
    if through == "both":
        comparisons.extend([(EARLY[1], "mean", "mean"), (LAST[1], "mean", "raw")])
    models = list(dict.fromkeys([(LAST[1], "raw"), *((t, kind) for t, kind, _ in comparisons)]))
    identities = {}
    curves = {
        "book": _read(root, books, "book", models, identities, qwen),
        "code": _read(root, code, "code", models, identities, qwen),
    }
    curves["book_code"] = (curves["book"] + curves["code"]) / 2
    for domain, matrix in curves.items():
        values = dict(zip(models, matrix[: len(models)], strict=True))
        for stop, candidate, reference in comparisons:
            delta = values[stop, candidate] - values[LAST[1], reference]
            passes = (delta * SIGNS <= TOLERANCE).all(axis=1)
            yield Comparison(
                PANEL,
                domain,
                stop,
                candidate,
                LAST[1],
                reference,
                LAST[1] / stop,
                _estimates(delta),
                bool(passes[0]),
                float(passes[1:].mean()),
            )
        if qwen:
            for (stop, kind), value in values.items():
                if kind == "mean" or stop == LAST[1]:
                    yield QwenComparison(PANEL, domain, stop, kind, "qwen_2b", _estimates(value - matrix[-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--through", choices=THROUGH, default="raw")
    parser.add_argument("--qwen", action="store_true")
    args = parser.parse_args()
    books, code = Panel(args.books, BOOKS_HASH), Panel(args.code, CODE_HASH)
    for row in evaluate(args.root, books, code, through=args.through, qwen=args.qwen):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
