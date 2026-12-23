# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Document-paired effects across independent data orders or paired strata.

Each --pair is a reference and treatment evaluated on the same bytes. Each
source gets equal weight after pooling bytes. Each pair gets equal weight
on every bootstrap draw. Intervals condition on the observed training runs.
Use two pairs to estimate the change in treatment effect between them.
For a factorial, pair the two exposure levels at each attention setting,
then interchange the two factors. A single pair gives the joint effect.

    uv run python -m logbooks.169-mochiko-context.paired_effect \
        --corpus panel.jsonl.gz --sources book code --caps 4k 8k 16k 32k \
        --pair std1.jsonl joint1.jsonl --pair std2.jsonl joint2.jsonl
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .analysis import Estimate, _estimate, matched_draws


@dataclass(frozen=True)
class Effect:
    metric: str
    reference: Estimate
    treatment: Estimate
    change: Estimate
    by_pair: tuple[Estimate, ...]
    interaction: Estimate | None


def _effect(name: str, data: np.ndarray) -> Effect:
    paired = data.reshape(len(data), -1, 2)
    reference, treatment = paired.mean(axis=1).T
    changes = (paired[:, :, 1] - paired[:, :, 0]).T
    return Effect(
        name,
        _estimate(reference),
        _estimate(treatment),
        _estimate(treatment - reference),
        tuple(map(_estimate, changes)),
        _estimate(changes[1] - changes[0]) if len(changes) == 2 else None,
    )


def effects(pairs: list[tuple[Path, Path]], corpus: Path, sources: list[str], caps: list[str]) -> list[Effect]:
    """Compare per-window loss and the gain from each cap to the full prompt."""
    files = [path for pair in pairs for path in pair]
    if len(set(files)) != len(files):
        raise ValueError("Repeated files would change the weighting of training runs")
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Supply distinct evaluation sources")
    if not caps or len(set(caps)) != len(caps) or "full" in caps:
        raise ValueError("Use distinct shorter context caps")
    changes = []
    for cap in caps:
        draws = matched_draws(files, corpus, sources, cap)
        short, full = np.mean([draws[s] for s in sources], axis=0).transpose(2, 0, 1)
        if cap == caps[0]:
            changes.append(_effect("full", full))
        changes.append(_effect(cap, short))
        changes.append(_effect(f"gain_{cap}", short - full))
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", dest="pairs", type=Path, nargs=2, action="append", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--caps", nargs="+", required=True)
    for effect in effects(**vars(parser.parse_args())):
        print(json.dumps(asdict(effect), allow_nan=False))


if __name__ == "__main__":
    main()
