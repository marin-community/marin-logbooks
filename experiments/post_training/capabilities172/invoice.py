# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Synthetic print-shop invoices with paired quantity revisions."""

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    case_id: str
    level: str
    quantity: int
    revised_quantity: int
    total: int
    revised_total: int
    first_limit: int
    first_rate: int
    second_count: int
    second_rate: int
    final_rate: int
    setup_fee: int
    waiver_quantity: int

    def facts(self, quantity: int) -> str:
        """Render invoice terms for the given order quantity."""
        text = (
            f"An institutional print shop order is for {quantity} posters. "
            f"The first {self.first_limit} posters cost {self.first_rate} credits each. "
        )
        if self.second_count:
            text += f"The next {self.second_count} posters cost {self.second_rate} credits each. "
        text += f"Every remaining poster costs {self.final_rate} credits each. "
        if self.setup_fee:
            text += f"The order has a setup fee of {self.setup_fee} credits. "
        if self.waiver_quantity:
            text += f"The setup fee is waived when the order contains at least {self.waiver_quantity} posters. "
        return text.strip()


def _total(
    quantity: int,
    first_limit: int,
    first_rate: int,
    second_count: int,
    second_rate: int,
    final_rate: int,
    setup_fee: int,
    waiver_quantity: int,
) -> int:
    first = min(quantity, first_limit)
    second = min(max(quantity - first_limit, 0), second_count)
    remaining = quantity - first - second
    fee = setup_fee if not waiver_quantity or quantity < waiver_quantity else 0
    return first * first_rate + second * second_rate + remaining * final_rate + fee


def cases(seed: int, per_level: int) -> tuple[Case, ...]:
    """Generate paired invoice cases, balanced by revision direction within each level."""
    rng = random.Random(seed)
    result = []
    for level in ("lower", "medium", "upper"):
        seen = set()
        for index in range(per_level):
            while True:
                first_limit = rng.randint(6, 12)
                first_rate = rng.randint(7, 12)
                second_count = 0 if level == "lower" else rng.randint(3, 8)
                second_rate = first_rate - rng.randint(1, 2)
                final_rate = second_rate if not second_count else second_rate - rng.randint(1, 2)
                boundary = first_limit + second_count
                low = boundary - rng.randint(1, 3)
                high = boundary + rng.randint(1, 3)
                setup_fee = 0 if level == "lower" else rng.randint(4, 12)
                waiver_quantity = rng.randint(low + 1, high) if level == "upper" else 0
                terms = (first_limit, first_rate, second_count, second_rate, final_rate, setup_fee, waiver_quantity)
                signature = (low, high, *terms)
                low_total = _total(low, *terms)
                high_total = _total(high, *terms)
                if signature not in seen and low_total != high_total:
                    seen.add(signature)
                    break
            if index % 2:
                quantity, revised_quantity = high, low
                total, revised_total = high_total, low_total
            else:
                quantity, revised_quantity = low, high
                total, revised_total = low_total, high_total
            result.append(
                Case(
                    f"invoice-{seed}-{level}-{index:03d}",
                    level,
                    quantity,
                    revised_quantity,
                    total,
                    revised_total,
                    *terms,
                )
            )
    return tuple(result)
