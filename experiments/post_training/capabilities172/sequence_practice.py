# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Training-only matched practice in revising two quantities from conversation history."""

import random
from dataclasses import dataclass
from enum import StrEnum


class Treatment(StrEnum):
    RECALL = "recall"
    RESTATED = "restated"


@dataclass(frozen=True)
class Example:
    """One five-message problem with a single exact integer target."""

    case_id: str
    domain: str
    messages: tuple[dict[str, str], ...]
    expected: str


# Each story uses two quantities whose product is combined with an invariant.
_STORIES = (
    ("weaving", "rows", "stitches per row", "finishing stitches", "stitches in all"),
    ("parcel_loading", "pallets", "parcels per pallet", "loose parcels", "parcels in all"),
    ("astronomy", "observation cycles", "images per cycle", "calibration images", "images in all"),
    ("pottery", "shelves", "bowls per shelf", "cooling bowls", "bowls in all"),
)


def example(seed: int, block: int, index: int, treatment: Treatment) -> Example:
    """Build one of 16 matched groups in a 32-block training set."""
    return with_foils(seed, block, index, treatment).example


@dataclass(frozen=True)
class Outcome:
    """The requested sources and all totals resulting from other source choices."""

    example: Example
    wrong_a: str
    wrong_b: str
    wrong_both: str
    sources: tuple[str, str]


def with_foils(seed: int, block: int, index: int, treatment: Treatment) -> Outcome:
    """Derive all three results from one draw of the same history."""
    if block not in range(32) or index not in range(16):
        raise ValueError("Expected a block in 0..31 and index in 0..15")
    rng = random.Random(f"sequence-practice-v1:{seed}:{block}:{index}")
    use_current_a = bool(index & 1)
    use_current_b = bool(index & 2)
    sign_a = 1 if index & 4 else -1
    sign_b = 1 if index & 8 else -1
    # Each story sees each source combination and each combination of signs once per block.
    story = _STORIES[(block + index % 4 + index // 4) % len(_STORIES)]
    domain, a_name, b_name, fixed_name, result_name = story
    for _ in range(1000):
        first_a, first_b = rng.randint(15, 39), rng.randint(12, 30)
        current_a = first_a + rng.choice((-5, -3, 3, 5))
        current_b = first_b + rng.choice((-6, -4, 4, 6))
        amount_a, amount_b = rng.randint(1, 4), rng.randint(1, 4)
        fixed = rng.randint(7, 41)
        selected_a = current_a if use_current_a else first_a
        selected_b = current_b if use_current_b else first_b
        final_a, final_b = selected_a + sign_a * amount_a, selected_b + sign_b * amount_b
        # Prevent a wrong selection of either historical value from producing the same total.
        alternatives = {
            (a + sign_a * amount_a) * (b + sign_b * amount_b) + fixed
            for a in (first_a, current_a)
            for b in (first_b, current_b)
        }
        if len(alternatives) == 4 and alternatives.isdisjoint(
            {first_a * first_b + fixed, current_a * current_b + fixed}
        ):
            break
    else:
        raise ValueError("Could not construct distinct source outcomes")
    initial = (
        f"For a {domain.replace('_', ' ')} calculation, use {first_a} {a_name} and {first_b} {b_name}. "
        f"There are also {fixed} {fixed_name}, unchanged throughout. "
        f"The total is {a_name} multiplied by {b_name}, plus those {fixed_name}. "
        f"How many {result_name}? Return only the integer."
    )
    second = f"Change to {current_a} {a_name} and {current_b} {b_name}. How many {result_name}? Return only the integer."
    source_a = "most recent" if use_current_a else "initial"
    source_b = "most recent" if use_current_b else "initial"
    action_a = "add" if sign_a > 0 else "subtract"
    action_b = "add" if sign_b > 0 else "subtract"
    final = (
        f"Start from the {source_a} number of {a_name} and {action_a} {amount_a}. "
        f"Start from the {source_b} number of {b_name} and {action_b} {amount_b}. "
        f"Using the unchanged {fixed_name}, how many {result_name}? Return only the integer."
    )
    if treatment == Treatment.RESTATED:
        final = (
            f"The {source_a} number of {a_name} was {selected_a}. "
            f"The {source_b} number of {b_name} was {selected_b}. " + final
        )
    problem = Example(
        case_id=f"sequence-{seed}-{block:02d}-{index:02d}",
        domain=f"sequence_{domain}",
        messages=(
            {"role": "user", "content": initial},
            {"role": "assistant", "content": str(first_a * first_b + fixed)},
            {"role": "user", "content": second},
            {"role": "assistant", "content": str(current_a * current_b + fixed)},
            {"role": "user", "content": final},
        ),
        expected=str(final_a * final_b + fixed),
    )
    other_a = first_a if use_current_a else current_a
    other_b = first_b if use_current_b else current_b
    return Outcome(
        example=problem,
        wrong_a=str((other_a + sign_a * amount_a) * final_b + fixed),
        wrong_b=str(final_a * (other_b + sign_b * amount_b) + fixed),
        wrong_both=str((other_a + sign_a * amount_a) * (other_b + sign_b * amount_b) + fixed),
        sources=(source_a, source_b),
    )
