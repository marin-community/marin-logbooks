# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind generated factual questions to verified candidate counts."""


def uniqueness_receipt(seed: dict) -> dict[str, int]:
    """Require one same-label entity and one relation value in the pinned census."""
    receipt = {
        "same_label_candidates": seed.get("same_label_candidates"),
        "relation_candidates": seed.get("relation_candidates"),
    }
    if any(type(count) is not int or count != 1 for count in receipt.values()):
        raise ValueError("A SimpleQA question must have exactly one source candidate")
    return receipt
