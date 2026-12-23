# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Offline paired timeline probes. One family has nine crossed conditions."""

import random
import string
from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class Case:
    case_id: str
    family_id: str
    level: int
    question: str
    expected: str
    physical_answer: str
    event_count: int
    latest_event: str
    last_displayed_event: str


def cases() -> list[Case]:
    """Generate 96 fresh families, each crossed over time and physical order."""
    result = []
    labels = ("set_a", "set_b", "cancel")
    for level, noise_count in enumerate((1, 4, 7), 1):
        for index in range(32):
            family = f"journal-switch-v1-{level}-{index:02d}"
            rng = random.Random(family)
            items = [f"ITEM{n:04d}" for n in rng.sample(range(1000, 10000), noise_count + 1)]
            target = items[0]
            header = items.copy()
            rng.shuffle(header)
            codes = set()
            while len(codes) < noise_count + 2:
                codes.add("".join(rng.choices(string.ascii_uppercase, k=5)))
            codes = sorted(codes)
            rng.shuffle(codes)
            actions = {
                "set_a": f"SET {target} TO {codes[0]}",
                "set_b": f"SET {target} TO {codes[1]}",
                "cancel": f"CANCEL {target}",
            }
            answers = {"set_a": codes[0], "set_b": codes[1], "cancel": "NONE"}
            times = rng.sample(range(1, 60), noise_count + 3)
            target_times = sorted(times[:3])
            noise = [f"08:{times[i + 3]:02d} SET {item} TO {codes[i + 2]}" for i, item in enumerate(items[1:])]
            rng.shuffle(noise)
            positions = sorted(rng.sample(range(noise_count + 3), 3))
            time_order = rng.sample(labels, len(labels))
            line_order = rng.sample(labels, len(labels))
            for latest, last in product(labels, repeat=2):
                chronological = [label for label in time_order if label != latest] + [latest]
                displayed = [label for label in line_order if label != last] + [last]
                timestamp = dict(zip(chronological, target_times, strict=True))
                target_lines = iter(f"08:{timestamp[label]:02d} {actions[label]}" for label in displayed)
                noise_lines = iter(noise)
                lines = [next(target_lines) if i in positions else next(noise_lines) for i in range(noise_count + 3)]
                question = (
                    f"Items {', '.join(header)} have a timestamped event journal. "
                    "Read entries in chronological order using their timestamps, ignoring line order. "
                    "SET replaces an item's code. CANCEL clears its current code until a later SET. "
                    "If no code is assigned, answer NONE.\n"
                    + "\n".join(lines)
                    + f"\nAfter all events, what code is assigned to {target}?"
                )
                result.append(
                    Case(
                        f"{family}-{latest}-{last}",
                        family,
                        level,
                        question,
                        answers[latest],
                        answers[last],
                        len(lines),
                        latest,
                        last,
                    )
                )
    return result
