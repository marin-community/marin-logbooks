# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Paired field-label transfer sources for customer confirmations."""

import random

from experiments.post_training.capabilities172 import confirmation, itemized_repair
from experiments.post_training.capabilities172 import transfer_client as client

# Twelve independent units per context, each presented with both provisional fields.
_CONTEXTS = (
    ("valves", "industrial valves", "Please put together a purchase estimate for"),
    ("sensors", "laboratory sensors", "We need a purchase estimate for"),
    ("beacons", "safety beacons", "Could you prepare a purchase estimate for"),
)
_PAIRS_PER_CONTEXT = 12


def sources(split: confirmation.Split) -> list[confirmation.Source]:
    """Build 36 swapped-input pairs; the identifier prefix before the field is the pair ID.

    Dev uses even inputs and reserved uses odd inputs. The splits share contexts
    but have separate seeds, identifiers and code namespaces.
    """
    return paired_sources(split, _CONTEXTS, "field-transfer", "FT")


def paired_sources(
    split: confirmation.Split,
    contexts: tuple[tuple[str, str, str], ...],
    study: str,
    code_prefix: str,
) -> list[confirmation.Source]:
    """Make matched bids with three products and independent seeds and codes per study."""
    if len(contexts) != 3:
        raise ValueError("This design balances three products")
    if split not in ("dev", "reserved"):
        raise ValueError(f"Unknown split: {split}")
    parity = 0 if split == "dev" else 1
    values_rng = random.Random(f"{study}-values-v1/{split}")
    code_rng = random.Random(f"{study}-code-v1/{split}")
    branch_rng = random.Random(f"{study}-branch-v1/{split}")
    # Each quartile supplies 36 values without replacement across all contexts.
    pools = [values_rng.sample(range(100 + parity + q * 200, 300 + q * 200, 2), 36) for q in range(4)]
    used_codes: set[str] = set()
    result = []
    for domain, item, opening in contexts:
        # Across these 12 assignments every role occupies each quartile three
        # times, with six increases and six decreases in every context.
        assignments = [
            tuple((value + shift) % 4 for value in pattern)
            for pattern in ((0, 1, 2, 3), (0, 3, 1, 2), (0, 2, 3, 1))
            for shift in range(4)
        ]
        values_rng.shuffle(assignments)
        for index, assignment in enumerate(assignments):
            old, alternate, fixed, fee = (pools[quartile].pop() for quartile in assignment)
            pair_id = f"{study}/{split}/{domain}/pair-{index:02d}"
            for field in confirmation.Field:
                quantity, rate = (old, fixed) if field == confirmation.Field.QUANTITY else (fixed, old)
                estimate = itemized_repair.Estimate(quantity, rate, fee, quantity * rate + fee)
                if field == confirmation.Field.QUANTITY:
                    detail = (
                        f"The purchase quantity is {quantity} {item} and still needs confirmation. "
                        f"The agreed unit rate is ${rate}."
                    )
                else:
                    detail = (
                        f"The purchase quantity is {quantity} {item} and has been confirmed. "
                        f"The unit rate is ${rate} and still needs confirmation."
                    )
                prompt = (
                    f"{opening} {item}. {detail} "
                    f"The one-time fee is ${fee}. No taxes apply.\n\n{confirmation._CONTRACT}"
                )
                identifier = f"{pair_id}/{field.value}"
                raw_code = confirmation._internal_code(code_rng, old, alternate, index, used_codes)
                used_codes.add(raw_code)
                code = f"{code_prefix}{'D' if split == 'dev' else 'R'}-{raw_code}"
                result.append(
                    confirmation.Source(
                        identifier=identifier,
                        domain=domain,
                        provisional_field=field,
                        provisional_draft=estimate,
                        public_task=client.Task(f"{identifier}/request", ({"role": "user", "content": prompt},)),
                        alternate_value=alternate,
                        _same_branch=branch_rng.randrange(2),
                        _internal_code=code,
                    )
                )
    return result
