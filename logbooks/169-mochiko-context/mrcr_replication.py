# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a fresh, balanced 65K OpenAI MRCR panel with the five frozen scoring conditions.

The width floor and distance use Marin tokens, as in corpus.retrieval. Both tokenizers
must reversibly encode every prompt and the separate answer body within 65,536 tokens.
--per-stratum sets the target per needle count and distance bin. Sparse bins release
their seats to other distances within the same needle count. Stop at equal group sizes.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from transformers import AutoTokenizer

from experiments.marin_tokenizer import marin_tokenizer

from .corpus import MRCR, SEED, TOKENIZER_REVISION, Example, retrieval_rows
from .long_agents import CONTEXT, write_panel
from .measure import grouped_trials, read_examples
from .mrcr import NEEDLES, _controls

# Same Base tokenizer as qwen.QwenScorer, without importing Torch for CPU panel construction.
QWEN = "Qwen/Qwen3.5-2B-Base"
QWEN_REVISION = "b1485b2fa6dfa1287294f269f5fb618e03d52d7c"
LOWER_BOUNDS = (4096, 16_384, 32_768)


def _digest(text: str) -> bytes:
    return hashlib.sha256(text.encode()).digest()


@dataclass
class _Seen:
    uids: set[str] = field(default_factory=set)
    prompts: set[str] = field(default_factory=set)
    targets: set[str] = field(default_factory=set)

    def add(self, example: Example) -> None:
        self.uids.add(example.uid)
        self.prompts.add(example.prompts["full"])
        self.targets.add(example.target)

    def overlap(self, example: Example) -> str | None:
        if example.uid in self.uids:
            return "uid"
        if example.prompts["full"] in self.prompts:
            return "full_prompt"
        if example.target in self.targets:
            return "target"
        return None


@dataclass(frozen=True)
class _Candidate:
    example: Example
    bin_start: int
    responses: frozenset[bytes]
    marin_width: int
    qwen_width: int


@dataclass(frozen=True)
class Support:
    """All cell keys give needle count and inclusive lower bound in Marin tokens."""

    per_stratum: int
    marin_eligible: dict[str, int]
    excluded_by_reason: dict[str, int]
    available: dict[str, int]
    selected: dict[str, int]
    repeated_assistant_bodies: int
    marin_full_width: tuple[int, int]
    qwen_full_width: tuple[int, int]


def _width(example: Example, tokenizer) -> int | None:
    # Use the scorer's exact reversible, separate prompt and target tokenizations.
    groups = grouped_trials(tokenizer, [example], None)
    widths = {trial.condition: trial.max_visible_keys + 1 for trials in groups.values() for trial in trials}
    return widths["full"] if max(widths.values()) <= CONTEXT else None


def _balanced(candidates: list[_Candidate], per_stratum: int) -> list[_Candidate]:
    """Fill the least represented distances first, preferring previously unseen assistant turns."""
    pools: dict[int, list[_Candidate]] = defaultdict(list)
    for candidate in candidates:
        count = candidate.example.needles
        assert count is not None and count in NEEDLES
        pools[count].append(candidate)
    # Break ties by a seeded UID order, independent of file iteration order.
    for pool in pools.values():
        pool.sort(key=lambda c: _digest(f"{SEED}/{c.example.uid}"))
    order = sorted(NEEDLES, key=lambda n: len(pools[n]))
    used = _Seen()
    responses = set()
    selected = []
    fills = Counter()
    for _ in range(per_stratum * len(LOWER_BOUNDS)):
        group = []
        for n in order:
            eligible = [c for c in pools[n] if used.overlap(c.example) is None]
            if not eligible:
                return selected
            best = min(eligible, key=lambda c: (fills[n, c.bin_start], len(c.responses & responses)))
            group.append(best)
            fills[n, best.bin_start] += 1
            used.add(best.example)
            responses.update(best.responses)
        selected.extend(group)
    return selected


def panel(marin, qwen, *, exclude: Iterable[Example], per_stratum: int) -> tuple[list[Example], Support]:
    """Select unseen official examples and report supply through the paired tokenizer checks."""
    if per_stratum <= 0:
        raise ValueError("A positive --per-stratum is required")
    blocked = _Seen()
    for example in exclude:
        if example.source == "mrcr":
            blocked.add(example)
    if not blocked.uids:
        raise ValueError("Supply the original MRCR panels with --exclude")

    counts = {f"{n}/{start}": 0 for n in NEEDLES for start in LOWER_BOUNDS}
    screened, available, selected = counts.copy(), counts.copy(), counts.copy()
    excluded = Counter()
    candidates = []
    for base, row in retrieval_rows(marin, CONTEXT):
        assert base.distance is not None
        start = max(bound for bound in LOWER_BOUNDS if bound <= base.distance)
        cell = f"{base.needles}/{start}"
        screened[cell] += 1
        if reason := blocked.overlap(base):
            excluded[reason] += 1
            continue
        example = _controls(base, row)
        marin_width = _width(example, marin)
        if marin_width is None:
            excluded["marin_context"] += 1
            continue
        qwen_width = _width(example, qwen)
        if qwen_width is None:
            excluded["qwen_context"] += 1
            continue
        replies = frozenset(_digest(m["content"]) for m in json.loads(row["prompt"]) if m["role"] == "assistant")
        candidates.append(_Candidate(example, start, replies, marin_width, qwen_width))
        available[cell] += 1

    chosen = _balanced(candidates, per_stratum)
    if not chosen:
        raise ValueError(f"No balanced MRCR replication panel possible. Supply {available}, exclusions {dict(excluded)}")
    responses = set()
    repeated = 0
    for candidate in chosen:
        selected[f"{candidate.example.needles}/{candidate.bin_start}"] += 1
        repeated += len(responses & candidate.responses)
        responses.update(candidate.responses)
    widths = [c.marin_width for c in chosen]
    other = [c.qwen_width for c in chosen]
    support = Support(
        per_stratum,
        screened,
        dict(excluded),
        available,
        selected,
        repeated,
        (min(widths), max(widths)),
        (min(other), max(other)),
    )
    return [c.example for c in chosen], support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exclude", nargs="+", required=True, help="All original MRCR panels, including 16K, 65K, 262K."
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-stratum", type=int, default=21, help="Target per distance and needle count. Default 21.")
    args = parser.parse_args()
    prior = [read_examples(path, 0, ["mrcr"]) for path in args.exclude]
    marin = AutoTokenizer.from_pretrained(marin_tokenizer, revision=TOKENIZER_REVISION)
    qwen = AutoTokenizer.from_pretrained(QWEN, revision=QWEN_REVISION)
    qwen.backend_tokenizer.normalizer = None
    examples, support = panel(
        marin, qwen, exclude=(ex for _, rows in prior for ex in rows), per_stratum=args.per_stratum
    )
    print(
        json.dumps(
            dict(
                mrcr_revision=MRCR,
                marin_revision=TOKENIZER_REVISION,
                qwen_revision=QWEN_REVISION,
                seed=SEED,
                excluded_panels=[digest for digest, _ in prior],
                support=asdict(support),
                examples=len(examples),
                dataset_hash=write_panel(args.out, examples),
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
