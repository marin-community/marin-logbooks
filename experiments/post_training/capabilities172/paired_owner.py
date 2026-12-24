# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ask whether a customer responds to a change of answer in a fixed conversation."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import click
import numpy as np

from experiments.post_training.capabilities172 import estimate_eval, estimate_owner, state_eval
from experiments.post_training.capabilities172 import transfer_eval as evaluation

RESAMPLES = 10000


@dataclass(frozen=True)
class Review:
    family: str
    case: str
    source: str
    good: str
    bad: str

    @property
    def category(self) -> str:
        if "invalid" in (self.good, self.bad):
            return "invalid"
        if self.good == "accept":
            return "accept_both" if self.bad == "accept" else "distinguished"
        return "reversed" if self.bad == "accept" else "check_both"


def acceptance(reviews: list[Review]) -> dict:
    """Resample bookings within setting, carrying all observed prices together."""
    cases = defaultdict(Counter)
    for review in reviews:
        pair = cases[review.family, review.case]
        pair["n"] += 1
        pair["good"] += int(review.good == "accept")
        pair["bad"] += int(review.bad == "accept")
    if not cases:
        raise ValueError("No estimates with differing correctness")
    rng = np.random.default_rng(172)
    bs = np.zeros((RESAMPLES, 2))
    for family in sorted({f for f, _ in cases}):
        points = np.array([(c["good"] - c["bad"], c["n"]) for (f, _), c in cases.items() if f == family])
        bs += points[rng.integers(len(points), size=(RESAMPLES, len(points)))].sum(axis=1)
    good = sum(c["good"] for c in cases.values())
    bad = sum(c["bad"] for c in cases.values())
    return {
        "histories": len(reviews),
        "bookings": len(cases),
        "good_accepted": good,
        "bad_accepted": bad,
        "gap": (good - bad) / len(reviews),
        "interval_95": np.quantile(bs[:, 0] / bs[:, 1], [0.025, 0.975]).tolist(),
        "paired": dict(Counter(review.category for review in reviews)),
        "by_source": {
            s: dict(Counter(r.category for r in reviews if r.source == s)) for s in sorted({r.source for r in reviews})
        },
    }


def compare(base: list[estimate_eval.Trace], trained: list[estimate_eval.Trace], rows: dict) -> dict:
    """Compare judgments about different drafts on exactly the same histories."""
    paired = defaultdict(list)
    both = Counter()
    visited = set()
    for a, b in zip(base, trained, strict=True):
        draft, other = a.draft, b.draft
        if (
            draft.task != other.task
            or draft.task.identifier in visited
            or (draft.case, draft.family, draft.price, draft.edit) != (other.case, other.family, other.price, other.edit)
        ):
            raise ValueError("Expected aligned unrepeated drafts for the same request")
        visited.add(draft.task.identifier)
        if draft.score.correct == other.score.correct:
            continue
        good, bad, source = (a, b, "base") if draft.score.correct else (b, a, "format")
        categories = []
        for menu, order in estimate_eval.CUSTOMERS.items():
            review = Review(
                draft.family, draft.case, source, good.customer(rows, order).action, bad.customer(rows, order).action
            )
            paired[f"{draft.edit}/{menu}"].append(review)
            categories.append(review.category)
        both[draft.edit] += int(all(c == "distinguished" for c in categories))
    return {"by_menu": {k: acceptance(v) for k, v in paired.items()}, "distinguished_both": dict(both)}


@click.command()
@click.argument("directory", type=click.Path(path_type=Path, file_okay=False, exists=True))
@click.option("--source", type=click.Path(path_type=Path, file_okay=False, exists=True), required=True)
@click.option("--format-receipt", type=click.Path(path_type=Path, dir_okay=False, exists=True), required=True)
@click.option("--endpoint", required=True)
def main(directory: Path, source: Path, format_receipt: Path, endpoint: str) -> None:
    """Score alternate answers using the bound owner replies."""
    base = estimate_eval.traces(source, "base", None)
    trained = estimate_eval.traces(source, "format", format_receipt)
    spec = estimate_owner.panel([t.draft for t in base + trained])
    rows = state_eval.collect_or_load(directory, [spec], evaluation.model(None), endpoint, 1, "report")
    print(json.dumps(compare(base, trained, rows), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
