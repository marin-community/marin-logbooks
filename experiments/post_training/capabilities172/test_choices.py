# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check choice practice by solving the rendered tasks independently."""

import re
from collections import Counter
from collections.abc import Iterator

from experiments.post_training.capabilities172 import core_tasks, materialize


def _paths(text: str, k: int, letters: str) -> Iterator[str]:
    edges = set(re.findall(r"([A-Z]) to ([A-Z])", text))
    stack = list(letters)
    while stack:
        path = stack.pop()
        if len(path) == k:
            yield path
        else:
            stack.extend(path + v for u, v in edges if u == path[-1] and v not in path)


def _possible(text: str, selected: str) -> bool:
    if "mosaic" in text:
        occupied = []
        for label, first, second in re.findall(r"([A-Z]) covers (\d+) and (\d+)", text):
            if label in selected:
                occupied.extend([first, second])
        return len(set(occupied)) == 2 * len(selected)
    if "gallery" in text:
        seats = text.split("order ")[1].split(".")[0].split(", ")
        flags = [c in selected for c in seats]
        return not any(flags[i] and flags[i - 1] for i in range(len(flags)))
    colors = re.findall(r"specimens are ([A-Z, ]+)\.", text)
    assert len(colors) == 2
    return all(
        sum(c in group for c in selected) >= int(count)
        for count, group in zip(re.findall(r"at least (\d+)", text), colors, strict=True)
    )


def _answers(text: str) -> dict[str, int]:
    points = {c: int(n) for c, n in re.findall(r"([A-Z])=(\d+)", text)}
    k = int(text.split("exactly ")[1].split()[0])
    labels = "".join(sorted(points))
    if "waypoints" in text:
        options = list(_paths(text, k, labels))
    else:
        options = []
        for mask in range(1 << len(labels)):
            if mask.bit_count() != k:
                continue
            option = "".join(c for i, c in enumerate(labels) if mask & (1 << i))
            if _possible(text, option):
                options.append(option)
    return {answer: sum(points[c] for c in answer) for answer in options}


def test_constrained_choices_and_matched_direct_slots():
    prior = materialize._training_tasks(materialize.ARMS["direct2"])
    changed = materialize._training_tasks(materialize.ARMS["choice"])
    seen = set()
    for offset in range(0, 4096, 128):
        origins = Counter()
        choices = Counter()
        for a, b in zip(prior[offset : offset + 128], changed[offset : offset + 128], strict=True):
            domain = b.source.dataset.rsplit("/", 1)[1]
            if a == b:
                origins[domain] += 1
                continue
            (event,) = b.context.events
            text = event.content
            assert text and event.role == "user" and text not in seen
            seen.add(text)
            candidates = _answers(text)
            assert len(candidates) >= 2
            (answer,) = b.grader.parameters["expected"]
            score = candidates.pop(answer)
            assert score > max(candidates.values()), text
            choices[domain] += 1
        assert origins == {domain: 16 for domain in core_tasks.DOMAINS}
        assert choices == {domain: 16 for domain in ("tiles", "specimens", "route", "gallery")}
