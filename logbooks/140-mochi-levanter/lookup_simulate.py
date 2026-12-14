# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score deterministic suffix drafts against fixed, realized output paths."""

from collections import Counter
from enum import StrEnum
from typing import NamedTuple


class Variant(StrEnum):
    FIRST = "first"
    LAST = "last"
    LAST_FILL = "upstream_last_fill"


class Match(NamedTuple):
    length: int
    first: int
    last: int


def suffix_matches(tokens: tuple[int, ...], prompt_size: int) -> list[Match | None]:
    """Index only completed prefixes. Each pointer addresses the token following an earlier suffix."""
    matches = [None] * (len(tokens) - prompt_size)
    if len(matches) < 2:
        return matches
    seen = {}
    for end in range(2, len(tokens)):
        best = None
        for n in range(2, min(end, 4) + 1):
            key = tokens[end - n : end]
            previous = seen.get(key)
            if previous is None:
                seen[key] = (end, end)
                continue
            first, last = previous
            if end > prompt_size:
                best = Match(n, first, last)
            seen[key] = (first, end)
        if end > prompt_size:
            matches[end - prompt_size] = best
    return matches


def simulate(tokens, matches, variant: Variant, width: int) -> Counter:
    """Include the first target-only draw and clip proposals to the recorded trajectory."""
    score = Counter(sequences=1, emitted=len(matches), rounds=1)
    offset = len(tokens) - len(matches)
    end = offset + 1
    while end < len(tokens):
        match = matches[end - offset]
        score["rounds"] += 1
        if match is None:
            score["no_match"] += 1
            source = end
        else:
            score[f"n{match.length}"] += 1
            source = match.first if variant == Variant.FIRST else match.last
        available = end - source
        remaining = len(tokens) - end
        slots = min(width, remaining)
        if variant != Variant.LAST_FILL:
            slots = min(slots, available)
        score["slots"] += slots
        score["fill_slots"] += max(0, slots - available)
        accepted = 0
        for i in range(slots):
            draft = tokens[source + i] if i < available else tokens[end - 1]
            if draft != tokens[end + i]:
                break
            accepted += 1
        score["accepted"] += accepted
        score["fill_accepted"] += max(0, accepted - available)
        if accepted == remaining:
            score["terminal_hits"] += 1
            break
        if accepted < slots:
            score["corrections"] += 1
        elif slots:
            score["bonuses"] += 1
        else:
            score["ordinary"] += 1
        end += accepted + 1
    return score


COUNT_KEYS = (
    "sequences",
    "emitted",
    "rounds",
    "no_match",
    "n2",
    "n3",
    "n4",
    "ordinary",
    "corrections",
    "bonuses",
    "terminal_hits",
    "slots",
    "accepted",
    "fill_slots",
    "fill_accepted",
)


def report(score: Counter) -> dict:
    """Pool tokens and rounds before division."""
    rounds = score["rounds"]
    emitted = score["emitted"]
    assert emitted == rounds + score["accepted"] - score["terminal_hits"]
    assert rounds == sum(score[key] for key in ("sequences", "no_match", "n2", "n3", "n4"))
    assert rounds == sum(score[key] for key in ("sequences", "ordinary", "bonuses", "corrections", "terminal_hits"))
    return {
        **{key: score[key] for key in COUNT_KEYS},
        "emitted_per_round": emitted / rounds,
        "accepted_per_slot": score["accepted"] / score["slots"] if score["slots"] else None,
        "rounds_saved_fraction": 1 - rounds / emitted,
    }
