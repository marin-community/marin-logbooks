# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Direct practice on choices constrained by overlap, quotas, position or direction."""

import itertools
import random
from collections.abc import Callable, Iterable
from string import ascii_uppercase

from experiments.post_training.capabilities172.core_tasks import CoreCase

Options = tuple[str, ...]
Candidate = tuple[str, ...]
Problem = tuple[str, Iterable[Candidate]]
_SET_RULE = "Give the selected letters in alphabetical order with no spaces."


def _mosaic(rng: random.Random, labels: Options, k: int) -> Problem:
    cells = {label: set(rng.sample(range(1, 9), 2)) for label in labels}
    manifest = ", ".join(f"{label} covers {' and '.join(map(str, sorted(pair)))}" for label, pair in cells.items())
    text = f"Pick exactly {k} tiles for a mosaic. No two selected tiles may cover the same cell. {manifest}."
    return text, (c for c in itertools.combinations(labels, k) if len(set().union(*(cells[i] for i in c))) == k * 2)


def _specimens(rng: random.Random, labels: Options, k: int) -> Problem:
    red, striped = (set(rng.sample(labels, rng.randint(k, len(labels) - 1))) for _ in range(2))
    minimum_red, minimum_striped = rng.randint(1, k - 1), rng.randint(1, k - 1)
    text = (
        f"Choose exactly {k} specimens. The red specimens are {', '.join(sorted(red))}. "
        f"The striped specimens are {', '.join(sorted(striped))}. "
        f"Select at least {minimum_red} red and at least {minimum_striped} striped. "
        "One specimen can count toward both requirements."
    )
    return text, (
        c
        for c in itertools.combinations(labels, k)
        if len(red.intersection(c)) >= minimum_red and len(striped.intersection(c)) >= minimum_striped
    )


def _ring(rng: random.Random, labels: Options, k: int) -> Problem:
    order = rng.sample(labels, len(labels))
    text = (
        f"A gallery displays paintings in a circle in the order {', '.join(order)}. "
        f"Choose exactly {k} paintings. No two can be neighbors. The first and last are neighbors."
    )
    neighbors = list(itertools.pairwise([*order, order[0]]))
    return text, (c for c in itertools.combinations(labels, k) if all(a not in c or b not in c for a, b in neighbors))


def _route(rng: random.Random, labels: Options, k: int) -> Problem:
    edges = {(a, b) for a, b in itertools.permutations(labels, 2) if rng.random() < 0.35}
    links = ", ".join(f"{a} to {b}" for a, b in sorted(edges))
    text = (
        f"Visit exactly {k} distinct waypoints in sequence, starting anywhere. "
        f"The only permitted directed steps are {links}."
    )
    return text, (c for c in itertools.permutations(labels, k) if all(edge in edges for edge in itertools.pairwise(c)))


_FAMILIES: dict[str, Callable[[random.Random, Options, int], Problem]] = {
    "tiles": _mosaic,
    "specimens": _specimens,
    "gallery": _ring,
    "route": _route,
}


def _case(domain: str, seed: int, index: int, width: int) -> CoreCase:
    rng = random.Random(f"ih172-choice-v1:{seed}:{domain}:{index}")
    labels = tuple(ascii_uppercase[:width])
    k = 2 if width == 5 else 3
    for _ in range(512):
        text, options = _FAMILIES[domain](rng, labels, k)
        points = dict(zip(labels, rng.sample(range(2, 40), width), strict=True))
        ranked = sorted((sum(points[i] for i in c), "".join(c)) for c in options)
        if len(ranked) < 2 or ranked[-1][0] == ranked[-2][0]:
            continue
        values = ", ".join(f"{i}={value}" for i, value in points.items())
        rule = "Give the visited letters in travel order with no spaces." if domain == "route" else _SET_RULE
        return CoreCase(
            case_id=f"choice-{seed}-{domain}-{index:04d}",
            domain=domain,
            level=width - 4,
            question=f"{text}\nPoints are {values}. Maximize the sum of points. {rule}",
            expected=ranked[-1][1],
            distractor=ranked[-2][1],
        )
    raise ValueError(f"No unique optimum for {domain} at {index}")


def replace_half(ordered: list[CoreCase], seed: int) -> list[CoreCase]:
    """Match 64 unchanged direct tasks in place and add 16 cases per new family per batch."""
    result = ordered.copy()
    for block in range(len(ordered) // 128):
        start = block * 128
        rng = random.Random(f"ih172-choice-order-v1:{seed}:{block}")
        positions = []
        for domain in sorted({c.domain for c in ordered[start : start + 128]}):
            candidates = [i for i in range(start, start + 128) if ordered[i].domain == domain]
            positions.extend(rng.sample(candidates, 16))
        rng.shuffle(positions)
        replacements = [_case(domain, seed, block * 16 + j, 5 + j % 4) for domain in _FAMILIES for j in range(16)]
        for position, case in zip(positions, replacements, strict=True):
            result[position] = case
    return result
