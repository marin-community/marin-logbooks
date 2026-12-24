# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Compare fixed d2048 stops through 6144 updates at 65K on the 79 and 238 panels.

    uv run python -m logbooks.169-mochiko-context.mean_stop \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --through raw

Use early to include the 5120 weight mean and both to include the 6144
mean too. Deltas subtract the reference from the candidate. A joint pass
allows at most .0005 higher 4K and full BPB and .0005 lower G4. The paired
bootstrap resamples documents, conditional on the trained checkpoints.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from .analysis import Estimate
from .budget_decision import SIGNS, TOLERANCE
from .direct_transfer import DOMAINS, Panel
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .long_transfer import DEVELOPMENT_HASH
from .mean_transfer import WINDOWS, _read
from .odds_transfer import _estimates

EARLY = ("d2048", 5120)
LAST = ("d2048", 6144)
THROUGH = ("raw", "early", "both")


@dataclass(frozen=True)
class Comparison:
    panel: str
    domain: str
    stop: int
    candidate: str
    endpoint: int
    reference: str
    token_ratio: float
    delta: dict[str, Estimate]
    passed: bool
    pass_fraction: float


def evaluate(root: Path, development: Panel, books: Panel, code: Panel, *, through: str = "raw") -> Iterator[Comparison]:
    """Open both raw windows, then only the requested means with shared identities across panels."""
    if through not in THROUGH:
        raise ValueError(f"Expected one of {THROUGH}")
    plan = {EARLY: through != "raw", LAST: through == "both"}
    comparisons = [(step, "raw", "raw") for step in (4608, 5120, 5632)]
    if plan[EARLY]:
        comparisons.append((EARLY[1], "mean", "raw"))
    if plan[LAST]:
        comparisons.extend([(EARLY[1], "mean", "mean"), (LAST[1], "mean", "raw")])

    mean_ids = {}
    panels = {
        "development": _read(root, development, "p65", DOMAINS, plan, mean_ids),
        "fresh": {
            **_read(root, books, "crossbooks65", ("book",), plan, mean_ids),
            **_read(root, code, "project65", ("code",), plan, mean_ids),
        },
    }
    for panel, curves in panels.items():
        curves["book_code"] = {k: (curves["book"][k] + curves["code"][k]) / 2 for k in plan}
        for domain, windows in curves.items():
            draws = {}
            for trial, include_mean in plan.items():
                for i, step in enumerate(WINDOWS[trial]):
                    draws[step, "raw"] = windows[trial][i]
                if include_mean:
                    draws[trial[1], "mean"] = windows[trial][-1]
            for stop, candidate, reference in comparisons:
                delta = draws[stop, candidate] - draws[LAST[1], reference]
                passes = (delta * SIGNS <= TOLERANCE).all(axis=1)
                yield Comparison(
                    panel,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--through", choices=THROUGH, default="raw")
    args = parser.parse_args()
    for row in evaluate(
        args.root,
        Panel(args.development, DEVELOPMENT_HASH),
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        through=args.through,
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
