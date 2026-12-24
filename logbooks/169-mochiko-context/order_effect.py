# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Paired 65K effects of matched document order or crossed training and scoring attention.

    uv run python -m logbooks.169-mochiko-context.order_effect \
        --root scratch/scores --development /tmp/m169-eval65-v1.jsonl.gz \
        --books /tmp/m169-crossbooks65-v1.jsonl.gz --code /tmp/m169-project65-v1.jsonl.gz \
        --recipient d768 --origin 128 --experiment order

The endpoint is twice the origin. Order branches from the standard
direct 16x growing save at the origin. For --experiment attention, use
origin 128 for the 256-update comparison at d768 or d1024. Attention
training starts at the 4K handoff. "standard" uses growing attention for
training and scoring. "both" uses anchored attention for both stages.
"train_only" and "score_only" apply anchored attention to one stage.
The interaction is the change in the scoring effect when switching
training from growing to anchored.

Positive effects increase loss for 4K, 16K and full BPB and improve G4
(4K minus full). Book_code averages book and code equally after pooling
target bytes within source. The 95% intervals resample documents jointly
across arms and views, conditional on these training runs.
"""

import argparse
import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .analysis import SEED, Estimate, _check_corpus, _check_match, _estimate, _select
from .direct_transfer import ATTENTION, CAPS, DOMAINS, METRICS, Panel, _metrics
from .fresh_transfer import BOOKS_HASH, CODE_HASH
from .horizon import _checkpoint
from .long_transfer import DEVELOPMENT_HASH, EXTENSIONS
from .normalized_transfer import RUNS
from .odds_transfer import ANCHORED, PILOTS
from .train import PUBLISHED_PREFIX

ORDER_HASHES = {
    ("d768", 128): ("0cd9a842", "2ce41459"),
    ("d1024", 128): ("aa2dcf63", "d6979709"),
    ("d1024", 384): ("38b630ab", "fb8b114f"),
    ("d1536", 256): ("44cb015d", "730c4334"),
    ("d1536", 1024): ("b127bf87", "80c9ffdc"),
}
type Experiment = Literal["order", "attention"]
type Estimates = dict[str, Estimate]


@dataclass(frozen=True)
class Arm:
    tag: str
    pilot: str
    attention: tuple = ATTENTION


@dataclass(frozen=True)
class Result:
    experiment: Experiment
    recipient: str
    origin: int
    target: int
    panel: str
    domain: str
    pilots: dict[str, str]
    levels: dict[str, Estimates]
    effects: dict[str, Estimates]


def _arms(size: str, origin: int, experiment: Experiment) -> dict[str, Arm]:
    if experiment == "attention":
        if origin != 128 or size not in ("d768", "d1024"):
            raise ValueError("Crossed attention uses d768 or d1024 at 256 updates")
        anchored = PILOTS[size, "anchored"]
        return {
            "standard": Arm("16gd4k", RUNS[size]),
            "score_only": Arm("16gd4kqa", RUNS[size], ANCHORED),
            "train_only": Arm("16ad4kqg", anchored),
            "both": Arm("16ad4k", anchored, ANCHORED),
        }
    if experiment != "order" or (size, origin) not in ORDER_HASHES:
        raise ValueError(f"Expected a registered order branch from {list(ORDER_HASHES)}")
    baseline = EXTENSIONS[size] if origin == 1024 else RUNS[size]
    mesh = "-n4cp4" if size == "d1536" else ""
    stem = f"cg169-{size}-65k-x16-{2 * origin}-direct4k-growing{mesh}"
    long_hash, short_hash = ORDER_HASHES[size, origin]
    return {
        "standard": Arm("16gd4k", baseline),
        "long_first": Arm(f"16gd4klf{origin}", f"{stem}-long-first-from{origin}-{long_hash}"),
        "short_first": Arm(f"16gd4ksf{origin}", f"{stem}-short-first-from{origin}-{short_hash}"),
    }


def _panel(
    root: Path, panel: Panel, tag: str, sources: tuple[str, ...], arms: dict[str, Arm], size: str, target: int
) -> dict[str, np.ndarray]:
    files = []
    for arm in arms.values():
        path = root / f"cg169-{tag}-{size}-65x{arm.tag}-u{target}-a.jsonl"
        run = _checkpoint(path)
        if (
            run.name != arm.pilot
            or run.location != (f"{PUBLISHED_PREFIX}/grug", "2026.12.23")
            or run.update != target
            or run.attention != arm.attention
        ):
            raise ValueError(f"Unexpected pilot, step or attention in {path}")
        files.append(_select(path, CAPS, sources))

    base = files[0]
    if next(iter(base.values())).dataset_hash != panel.sha256:
        raise ValueError(f"Unexpected panel digest in {tag}")
    _check_corpus(panel.corpus, base, CAPS, sources, 0)
    for scores in files[1:]:
        _check_match(base, scores)
        if any(row.n_tokens != base[key].n_tokens for key, row in scores.items()):
            raise ValueError(f"Changed target token counts in {tag}")
    return {s: _metrics(files, s, SEED + (tag != "p65")) for s in sources}


def _effects(y: dict[str, np.ndarray], experiment: Experiment) -> dict[str, np.ndarray]:
    standard = y["standard"]
    if experiment == "order":
        return {
            "long_minus_standard": y["long_first"] - standard,
            "short_minus_standard": y["short_first"] - standard,
            "long_minus_short": y["long_first"] - y["short_first"],
        }
    score, train, both = y["score_only"], y["train_only"], y["both"]
    return {
        "both_minus_standard": both - standard,
        "train_at_growing_score": train - standard,
        "train_at_anchored_score": both - score,
        "score_at_growing_train": score - standard,
        "score_at_anchored_train": both - train,
        "interaction": (both - train) - (score - standard),
    }


def _summaries(draws: dict[str, np.ndarray]) -> dict[str, Estimates]:
    return {
        name: {k: _estimate(v) for k, v in zip(METRICS, y.T, strict=True) if k != "G16"} for name, y in draws.items()
    }


def compare(
    root: Path, development: Panel, books: Panel, code: Panel, recipient: str, origin: int, experiment: Experiment
) -> Iterator[Result]:
    """Measure levels and paired treatment differences at one matched update budget."""
    arms = _arms(recipient, origin, experiment)
    target = 2 * origin
    panels = {
        "development": _panel(root, development, "p65", DOMAINS, arms, recipient, target),
        "fresh": {
            **_panel(root, books, "lcrossbooks65", ("book",), arms, recipient, target),
            **_panel(root, code, "lproject65", ("code",), arms, recipient, target),
        },
    }
    for panel, curves in panels.items():
        curves["book_code"] = (curves["book"] + curves["code"]) / 2
        for domain, draws in curves.items():
            levels = dict(zip(arms, draws.swapaxes(0, 1), strict=True))
            yield Result(
                experiment,
                recipient,
                origin,
                target,
                panel,
                domain,
                {name: arm.pilot for name, arm in arms.items()},
                _summaries(levels),
                _summaries(_effects(levels, experiment)),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--books", type=Path, required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--recipient", choices=("d768", "d1024", "d1536"), required=True)
    parser.add_argument("--origin", type=int, required=True)
    parser.add_argument("--experiment", choices=("order", "attention"), required=True)
    args = parser.parse_args()
    for row in compare(
        args.root,
        Panel(args.development, DEVELOPMENT_HASH),
        Panel(args.books, BOOKS_HASH),
        Panel(args.code, CODE_HASH),
        args.recipient,
        args.origin,
        args.experiment,
    ):
        print(json.dumps(asdict(row), allow_nan=False))


if __name__ == "__main__":
    main()
