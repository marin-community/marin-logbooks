# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Replicate fixed d2048 long-document odds comparisons on 96 books and 96 repositories.

    uv run python -m logbooks.169-mochiko-context.odds_replication --reference 8

The primary comparison uses 2048 updates on both arms. The 1536 and 1850
stops are exploratory. Differences subtract the requested reference from
16x. A joint pass allows .0005 higher 4K and full BPB and .0005 lower G4.
The secondary check also limits 16K BPB cost to .0005. Bootstrap draws pair
documents over every stop and history. Pool bytes within each source, then
give books and code equal weight in book_code.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import SEED, Estimate, _check_corpus, _check_match, _estimate, attention_settings, read_scores
from .budget_decision import SIGNS, TOLERANCE
from .corpus import TOKENIZER_REVISION
from .direct_transfer import ATTENTION, CAPS, Panel, _metrics
from .fresh_stop import BOOKS_HASH, CODE_HASH, PANEL
from .horizon import _handoff
from .normalized_transfer import RUNS
from .odds_savings import END, REFERENCES, SIZE
from .odds_transfer import PILOTS, _estimates
from .train import D2048_65K_VERSION, PUBLISHED_PREFIX

EXPLORATORY = (1536, 1850)


@dataclass(frozen=True)
class Comparison:
    panel: str
    domain: str
    reference_arm: int
    reference_update: int
    update_16x: int
    primary: bool
    difference: dict[str, Estimate]
    passed: bool
    joint_pass_fraction: float
    passed_with_16k: bool
    joint_pass_fraction_with_16k: float


def _read(root: Path, panel: Panel, source: str, reference: int) -> np.ndarray:
    tag = "newbooks65" if source == "book" else "fresh65"
    start = _handoff(SIZE, "ctx16k")
    files = []
    for weight, steps in ((16, (END, *EXPLORATORY)), (reference, (END,))):
        pilot = RUNS[SIZE] if weight == 16 else PILOTS[SIZE, weight]
        for step in steps:
            # All stops here belong to the original direct pilot, before the 4096 continuation.
            path = root / f"cg169-l{tag}-{SIZE}-65x{weight}gd4k-u{step}-a.jsonl"
            checkpoint = f"{PUBLISHED_PREFIX}/grug/{pilot}/{D2048_65K_VERSION}/checkpoints/step-{start + step}"
            with path.open() as rows:
                for row in map(json.loads, rows):
                    identity = row["size"], row["checkpoint"], attention_settings(row)
                    if identity != (SIZE, checkpoint, ATTENTION) or row.get("global_kv") is not None:
                        raise ValueError(f"Unexpected pilot, step or attention in {path}")
                    if row.get("tokenizer_revision", TOKENIZER_REVISION) != TOKENIZER_REVISION:
                        raise ValueError(f"Unexpected tokenizer in {path}")
            data = read_scores(path)
            if not files:
                if next(iter(data.values())).dataset_hash != panel.sha256:
                    raise ValueError(f"Unexpected corpus digest in {path}")
                _check_corpus(panel.corpus, data, CAPS, [source], 0)
            else:
                _check_match(files[0], data)
                if any(row.n_tokens != files[0][key].n_tokens for key, row in data.items()):
                    raise ValueError(f"Changed target token counts in {path}")
            files.append(data)
    return _metrics(files, source, SEED + 1)


def evaluate(root: Path, books: Panel, code: Panel, *, reference: int) -> Iterator[Comparison]:
    """Compare the fixed 16x stops with just the requested full-budget reference."""
    if reference not in REFERENCES:
        raise ValueError("Select the 4x or 8x reference")
    curves = {"book": _read(root, books, "book", reference), "code": _read(root, code, "code", reference)}
    curves["book_code"] = (curves["book"] + curves["code"]) / 2
    # direct_transfer._metrics returns 4K, full, G4, 16K and G16 in that order.
    for index, step in enumerate((END, *EXPLORATORY)):
        for source, values in curves.items():
            delta = values[:, index] - values[:, -1]
            passed = (delta[:, :3] * SIGNS <= TOLERANCE).all(axis=1)
            guarded = passed & (delta[:, 3] <= TOLERANCE)
            yield Comparison(
                PANEL,
                source,
                reference,
                END,
                step,
                step == END,
                {**_estimates(delta[:, :3]), "16k": _estimate(delta[:, 3])},
                bool(passed[0]),
                float(passed[1:].mean()),
                bool(guarded[0]),
                float(guarded[1:].mean()),
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--root", type=Path, default=Path("scratch/scores"))
    parser.add_argument("--books", type=Path, default=Path("/tmp/m169-newbooks65-v1.jsonl.gz"))
    parser.add_argument("--code", type=Path, default=Path("/tmp/m169-fresh65-v1.jsonl.gz"))
    parser.add_argument("--reference", type=int, choices=REFERENCES, required=True)
    args = parser.parse_args()
    books, code = Panel(args.books, BOOKS_HASH), Panel(args.code, CODE_HASH)
    for result in evaluate(args.root, books, code, reference=args.reference):
        print(json.dumps(asdict(result), allow_nan=False))


if __name__ == "__main__":
    main()
